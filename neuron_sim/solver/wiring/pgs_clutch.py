"""pgs_clutch inserted into the PGS solve after the mixed scan: torque-limited couplings between two DOFs.

Clutch k couples DOFs a and b (``Options(clutches=Clutches(...))``): it drives qvel[a] - ratio * qvel[b]
toward zero with at most torque_limit * engagement * timestep of impulse. It starts from the
velocity after the free step and the mixed rows, with the diagonal of the generalized inverse mass
as the shafts' response (the operator takes a diagonal), and adds the impulse (lambda at a,
-ratio * lambda at b) to the solve. Extra state: ``pgs_clutch_impulse`` and ``pgs_clutch_connected``
(the warm start of the next step, unless the model disables warm start) and ``pgs_clutch_engagement``
(initial ``Clutches.engagement``, writable through ``sim.solver("solver").write``).

The operator runs on the Sim's device: on ``"cpu"`` its NumPy reference, on ``"simulator"`` its kernel,
built once per clutch topology, DOF count and sweep count and launched with ``ops.launch``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.solver.wiring import _kernel_ports
from neuron_sim.types import DisableBit


def fields(count):
    """The extra state of ``count`` clutches."""
    return (FieldSpec('pgs_clutch_impulse', (count,), 'real', 'solve', 'pgs_clutch_impulse'),
            FieldSpec('pgs_clutch_connected', (count,), 'bool', 'solve', 'pgs_clutch_connected'),
            FieldSpec('pgs_clutch_engagement', (count,), 'real', 'solve', 'pgs_clutch_engagement'))


def check(model, shafts):
    """Refuse DOF indices outside the model."""
    from neuron_sim.errors import OptionsError

    if np.any(shafts >= model.nv):
        raise OptionsError(f'solver Options.clutches: clutches name DOFs beyond the model\'s {model.nv}')


def step(state, velocity, inverse, *, shafts, ratio, torque_limit, device):
    """Insert hook of the PGS solve: generalized impulse (E,V) and the clutch state it writes."""
    model, data = state.model, state.data
    nenv = velocity.shape[0]
    dtype = velocity.dtype
    ratio = np.broadcast_to(np.asarray(ratio, dtype), (nenv, len(shafts)))
    seed_valid = data.pgs_clutch_connected
    if model.opt.disableflags & DisableBit.WARMSTART:
        seed_valid = np.zeros_like(seed_valid)
    ports = dict(qvel=velocity, inv_inertia=np.diagonal(inverse, axis1=1, axis2=2).copy(), ratio=ratio,
                 torque_limit=np.broadcast_to(np.asarray(torque_limit, dtype), ratio.shape),
                 engagement=data.pgs_clutch_engagement, initial_impulse=data.pgs_clutch_impulse,
                 initial_valid=seed_valid)
    order, iterations = np.arange(len(shafts)), int(model.opt.iterations)
    if device == 'reference':
        result = ops.reference('pgs_clutch')(
            ports['qvel'], ports['inv_inertia'], shafts, ratio, ports['torque_limit'], ports['engagement'], state.dt,
            ports['initial_impulse'], seed_valid, order, iterations)
        row_impulse, connected = result.impulse, result.connected
    else:
        result = _kernel_ports.launch(
            'pgs_clutch', device, dict(shaft_id=np.asarray(shafts), order=order, iterations=iterations,
                                       shafts=velocity.shape[1]),
            {**ports, 'dt': np.full(nenv, state.dt, dtype)},
            {'impulse': (ratio.shape, dtype), 'connected': (ratio.shape, bool)})
        row_impulse, connected = result['impulse'], result['connected']
    impulse = np.zeros_like(velocity)
    np.add.at(impulse, (slice(None), shafts[:, 0]), row_impulse)
    np.add.at(impulse, (slice(None), shafts[:, 1]), -ratio * row_impulse)
    return impulse, {'pgs_clutch_impulse': row_impulse.astype(data.pgs_clutch_impulse.dtype),
                     'pgs_clutch_connected': connected.astype(bool)}
