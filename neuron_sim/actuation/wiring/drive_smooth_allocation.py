"""Force-stage member ``drive_smooth_allocation``: rate-limited allocation of the law's joint loads.

The joint loads of the law (``qfrc_actuator``) without the actuator gravity compensation are the
generalized force target: the transmission adds that compensation back once. Actuator forces within
``lower`` .. ``upper`` (a range containing zero, scaled by optional ``derate``), changing by at most
``rise`` / ``fall`` per second from the force of the previous step, minimize the weighted tracking error
(optional ``tracking_weight`` per dof) plus effort (``weight``) and change (``change_weight``) costs; they
replace the law forces. Optional ``available`` (scalar or one flag per actuator) takes an actuator out:
its force is zero. Optional ``rounds`` bounds the active-set iterations. State
``drive_smooth_allocation_previous`` (the force of the last step; zero at the start, or give it with
``Options(initial=...)``) is fed back on the next step; ``_unmet`` (target minus delivered joint loads)
reports the step.

On the simulator the step runs the operator's kernel (built once per actuator count, joint count and ``rounds``,
launched port by port); on cpu its NumPy reference.
"""

import functools
import types

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.core.actuation.static import tables
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import timestep
from neuron_sim.types import DisableBit

STAGE = 'force'
READS = ()
CONSTANTS = ('lower', 'upper', 'rise', 'fall')
OPTIONAL = ('derate', 'available', 'weight', 'change_weight', 'tracking_weight', 'rounds')


def state(constants):
    return (('previous', ('nu',), 'real'), ('unmet', ('nv',), 'real'))


def _target(m, d, load):
    """The law's joint loads without the actuator gravity compensation the transmission adds back.

    The law's loads are already clipped by the joint ``actuatorfrcrange``, so on a clipped joint this is
    not an exact inverse; the final transmission clips again.
    """
    groups = tables(m)
    if groups['has_gravcomp'] and not m.opt.disableflags & DisableBit.GRAVITY and np.any(m.opt.gravity):
        return load - (d.qfrc_gravcomp * groups['gravcomp']).astype(load.dtype, copy=False)
    return load


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant; each finite
    and scalar, per actuator (``tracking_weight`` per joint) or per environment: ``lower <= 0 <= upper``,
    ``rise`` and ``fall`` nonnegative, ``derate`` in [0, 1], ``weight``, ``change_weight`` and
    ``tracking_weight`` nonnegative with ``weight`` and ``change_weight`` not both zero; ``rounds`` None or a
    nonnegative integer."""
    name, shape = 'drive_smooth_allocation', (model.nu,)
    lower, upper = (chain.constant(name, key, constants[key], shape, env=nenv) for key in ('lower', 'upper'))
    if np.any(lower > 0) or np.any(upper < 0):
        chain.refuse(name, f'constants lower and upper must contain zero, got lower={constants["lower"]!r}, '
                           f'upper={constants["upper"]!r}')
    for key in ('rise', 'fall'):
        chain.constant(name, key, constants[key], shape, nonnegative=True, env=nenv)
    derate = chain.constant(name, 'derate', constants.get('derate', 1.), shape, nonnegative=True, env=nenv)
    if np.any(derate > 1):
        chain.refuse(name, f'constant derate must lie in [0, 1], got {derate[derate > 1].flat[0]!r}')
    weight, change = (chain.constant(name, key, constants.get(key, 1.), shape, nonnegative=True, env=nenv)
                      for key in ('weight', 'change_weight'))
    chain.constant(name, 'tracking_weight', constants.get('tracking_weight', 1.), (model.nv,), nonnegative=True,
                   env=nenv)
    try:
        idle = np.any((weight == 0) & (change == 0))
    except ValueError:
        chain.refuse(name, 'constants weight and change_weight carry environment axes of different lengths')
    if idle:
        chain.refuse(name, 'constants weight and change_weight must not both be zero for an actuator')
    rounds = constants.get('rounds')
    if rounds is not None and (isinstance(rounds, bool) or not isinstance(rounds, (int, np.integer)) or rounds < 0):
        chain.refuse(name, f'constant rounds must be None or a nonnegative integer, got {rounds!r}')


@functools.cache
def _kernel(nu, nv, rounds):
    return ops.build('drive_smooth_allocation', nu=nu, nv=nv, rounds=rounds)


def _launch(device, target, actuator_moment, previous, dt, lower, upper, rise, fall, *, available, derate=1,
            weight=1, change_weight=1, tracking_weight=1, rounds=None):
    """The kernel's outputs by output name, (nenv, nu) or (nenv, nv): every per-actuator value broadcast to
    (nenv, nu), ``tracking_weight`` to (nenv, nv), ``dt`` per environment."""
    nenv, nu, nv = actuator_moment.shape
    held = np.broadcast_to(available, (nenv, nu))
    if not (np.isfinite(target).all() and np.isfinite(actuator_moment[held]).all() and np.isfinite(previous[held]).all()):
        raise ValueError('drive_smooth_allocation: expected finite inputs on available axes')   # as the reference
    axes = {name: np.broadcast_to(value, (nenv, nu)) for name, value in (
        ('lower', lower), ('upper', upper), ('rise', rise), ('fall', fall), ('derate', derate),
        ('available', available), ('weight', weight), ('change_weight', change_weight))}
    outputs = ops.launch(_kernel(nu, nv, None if rounds is None else int(rounds)), device=device, target=target,
                         actuator_moment=actuator_moment, previous=previous, dt=np.broadcast_to(dt, (nenv,)),
                         tracking_weight=np.broadcast_to(tracking_weight, (nenv, nv)), **axes)
    return {name: value.reshape(nenv, -1).astype(previous.dtype) for name, value in outputs.items()}


def apply(m, d, ctrl, force, state, *, lower, upper, rise, fall, available=True, device='reference', **costs):
    candidate = force['actuator_force']
    arguments = (_target(m, d, force['qfrc_actuator']), d.actuator_moment, state['previous'],
                 timestep(m, candidate.dtype), lower, upper, rise, fall)
    if device != 'reference':
        result = types.SimpleNamespace(**_launch(device, *arguments, available=np.asarray(available, dtype=bool),
                                                 **costs))
    else:
        result = ops.reference('drive_smooth_allocation')(*arguments, available=np.asarray(available, dtype=bool),
                                                          **costs)
    return ({'actuator_force': result.actuator_force}, {'previous': result.history, 'unmet': result.unmet})
