"""Vector ties between PBD material points and FEM faces, projected after each step of the joined pbd-fem link.

Both topics advance in the step as they do alone; their advanced positions are the predictions the operator
projects, from the positions both had when the step started. The PBD start positions are its
``original_position``; the FEM start positions are kept by the link: a stage at the start of every step copies
the FEM ``position`` into the link's ``fem_start_position``, with a one-copy kernel on the simulator and trainium
devices (:func:`start_kernel`) and on the host on cpu. The stage names the FEM field as
``fem.position`` (``StepExtension.stored_as``), so it reads ``fem_position`` when FEM is attached next to another
topic that declares ``position`` (cloth, mpm). The projected positions and the velocities
recovered from them over the step are written to both topics. A fixed FEM node, and a PBD node that is fixed
or not valid, takes inverse mass zero. A PBD environment the advance does not step (``enabled`` false) keeps
its PBD state: its nodes take inverse mass zero and start from their ``position``, so the FEM is tied to them
where they are, and the projected PBD positions and velocities are written back only for the stepped
environments. The link carries the last multipliers (``interface_multiplier``,
``interface_history_valid``), which seed the next step where ``warm_start`` holds. The FEM ``dt`` must be the
model timestep.

One diverged environment does not reach the others or its own healthy side. An environment holds for the step
when a valid PBD node holds a NaN or an Inf in its start position, position or velocity, when an FEM node holds
one in its position, velocity or start position, or when a kept multiplier (``interface_history_valid`` true) is
not finite. The operator then sees finite stand-ins for that row and no tie in it; the row keeps its FEM and PBD
state as the advances left them and keeps its multipliers and ``interface_history_valid``, so the link reports it
(:func:`diverged`, ``Solver.diverged``) until ``sim.reset`` of it recovers it. The other rows step as they would
alone.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import finite_rows, merge
from neuron_sim.runtime import attach, layout
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.runtime.plan import Implementation, StepExtension
from neuron_sim.types import Binding

START = 'fem_start_position'


def _start(model, data):
    return data.replace(**{START: data.position.copy()})


START_BINDING = Binding('pbd_fem_interface_start', ('position',), (START,))
_START_SPEC = FieldSpec(START, ('nnode', 3), 'real', 'pre_step', START)


def start_kernel(model, G=1):
    """The kernel of the start stage: one copy of the FEM ``position`` (nnode, 3) of every environment into
    ``fem_start_position``, a batch of 128 environments per launch, through SBUF (one partition per environment).

    The kernel moves the float32 bits unchanged, so the start positions equal the FEM positions exactly, as the
    host copy of device "cpu" does."""
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv

    if G != 1:
        raise ValueError('pbd_fem_interface_start: G must be 1')
    shape = (128, 3 * int(layout.field_shapes(_START_SPEC, model)[0][0]))
    if shape[1] * 4 > _conv.CAPACITY:
        raise _conv.CapacityError(f'pbd_fem_interface_start: {shape[1] * 4} bytes per partition')

    @nki.jit
    def start(position):
        tile = nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=tile, src=position)
        out = nl.ndarray(shape, dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=tile)
        return out

    return _conv.Kernel(START_BINDING.segment, START_BINDING.reads, START_BINDING.writes, 1, {'DMA': 2},
                        shape[1] * 4, start, (shape,))


def start_stage():
    """The stage that keeps the FEM positions of the start of the step as the link's ``fem_start_position``: its
    host copy on device "cpu", :func:`start_kernel` on the simulator and trainium devices."""
    return StepExtension(START_BINDING, 'pre_step', (_START_SPEC,),
                         implementation=Implementation(START_BINDING, _start, start_kernel),
                         stored_as=(('position', 'fem.position'),))


def history(sim, constants):
    """The carried multipliers of the link and their initial arrays (no history)."""
    from neuron_sim.errors import OptionsError

    if 'fem_nodes' not in constants:
        raise OptionsError("coupling Options.terms: 'pbd_fem_interface' needs the constant fem_nodes")
    nenv, dtype = sim._data.nenv, sim._data.dtype
    count = len(attach.constant('coupling', 'pbd_fem_interface', 'fem_nodes', constants['fem_nodes'], integer=True,
                                ndim=2, width=3))
    specs = (FieldSpec('interface_multiplier', (count, 3), 'real', 'coupling', 'interface_multiplier'),
             FieldSpec('interface_history_valid', (count,), 'bool', 'coupling', 'interface_history_valid'))
    return specs, {'interface_multiplier': np.zeros((nenv, count, 3), dtype),
                   'interface_history_valid': np.zeros((nenv, count), bool)}


def _rows(nenv, value):
    """``(nenv,)`` bool: the rows of ``value`` that are finite everywhere."""
    return np.isfinite(np.asarray(value)).reshape(nenv, -1).all(axis=1)


def _diverged(fem, pbd, start, multiplier, history_valid):
    """``(nenv,)`` bool: the environments the link holds (see the module docstring)."""
    enabled = np.asarray(pbd['enabled'], bool)
    nenv = len(enabled)
    pbd_start = np.where(enabled[:, None, None], pbd['original_position'], pbd['position'])
    sound = finite_rows(np.asarray(pbd['valid'], bool), pbd_start, pbd['position'], pbd['velocity'])
    for value in (fem['position'], fem['velocity'], start):
        sound &= _rows(nenv, value)
    kept = np.asarray(history_valid, bool) & ~np.isfinite(np.asarray(multiplier)).all(axis=-1)
    return ~sound | kept.any(axis=1)


def diverged(sim, state):
    """``(nenv,)`` bool: the environments in which a valid PBD node holds a NaN or an Inf in its start position,
    position or velocity, an FEM node holds one in its position, velocity or start position, or a kept
    multiplier is not finite; ``state`` is the link state (a mapping)."""
    fem = sim.solver('fem').read('position', 'velocity')
    pbd = sim.solver('pbd').read('original_position', 'position', 'velocity', 'valid', 'enabled')
    return _diverged(fem, pbd, state[START], state['interface_multiplier'], state['interface_history_valid'])


def entry(sim, opt, start, multiplier, history_valid, device, *, pbd_nodes, pbd_weights, fem_nodes, fem_weights,
          compliance, interface_valid, iterations, warm_start=False):
    fem = sim.solver('fem').read('position', 'velocity', 'inv_mass', 'fixed', 'dt')
    pbd = sim.solver('pbd').read('original_position', 'position', 'velocity', 'inv_mass', 'fixed', 'valid',
                                 'enabled')
    enabled = np.asarray(pbd['enabled'], bool)
    dtype = fem['position'].dtype
    dt = dtype.type(opt.timestep)
    if np.any(fem['dt'] != dt):
        raise ValueError('pbd_fem_interface: the FEM dt must be the model timestep, by which PBD advances')
    # An environment the PBD advance did not step keeps an old original_position: start it from where it is.
    pbd_start = np.where(enabled[:, None, None], pbd['original_position'], pbd['position'])
    pbd_moving = pbd['valid'] & ~pbd['fixed'] & enabled[:, None]
    pbd_position, fem_position, fem_start = pbd['position'], fem['position'], np.asarray(start, dtype)
    fem_moving = ~np.asarray(fem['fixed'], bool)
    previous, previous_valid = np.asarray(multiplier, dtype), np.asarray(history_valid)
    bad = _diverged(fem, pbd, start, multiplier, history_valid)
    good = ~bad
    if bad.any():
        # A held row: finite stand-ins, no moving node and no tie, so the operator leaves it out.
        def held(value):
            value = np.asarray(value)
            return np.where(good.reshape(-1, *(1,) * (value.ndim - 1)), value, 0).astype(value.dtype)

        pbd_start, pbd_position, fem_position, fem_start, previous = map(
            held, (pbd_start, pbd_position, fem_position, fem_start, previous))
        pbd_moving = pbd_moving & good[:, None]
        fem_moving = fem_moving & good[:, None]
        previous_valid = previous_valid & good[:, None]
        ties = np.asarray(interface_valid)
        if ties.dtype == np.bool_:
            interface_valid = np.broadcast_to(ties, previous_valid.shape) & good[:, None]
    result = ops.run('pbd_fem_interface', dt, pbd_start, pbd_position,
                     np.where(pbd_moving, pbd['inv_mass'], 0).astype(dtype), pbd['valid'],
                     np.asarray(pbd_nodes), pbd_weights, fem_start, fem_position,
                     np.where(fem_moving, fem['inv_mass'], 0).astype(dtype), np.ones(fem['fixed'].shape, bool),
                     np.asarray(fem_nodes), fem_weights, compliance, interface_valid, iterations,
                     previous_multiplier=previous, previous_valid=previous_valid,
                     previous_timestep=dt, warm_start=warm_start, device=device)
    sim.solver('fem').write(position=merge(good, fem['position'], np.asarray(result.fem_position, dtype)),
                            velocity=merge(good, fem['velocity'], np.asarray(result.fem_velocity, dtype)))
    attach.write_state(sim, pbd_position=merge(enabled & good, pbd['position'], result.pbd_position),
                       pbd_velocity=merge(enabled & good, pbd['velocity'], result.pbd_velocity))
    return {'multiplier': merge(good, np.asarray(multiplier, dtype), np.asarray(result.multiplier, dtype)),
            'history_valid': merge(good, np.asarray(history_valid, bool), np.asarray(result.history_valid, bool)),
            'result': result}
