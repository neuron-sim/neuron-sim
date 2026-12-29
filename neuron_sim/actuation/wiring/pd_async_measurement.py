"""PD law ``pd_async_measurement``: coupled implicit joint PD on fused, asynchronous sensor packets.

Every joint is a hinge or a slide. Position and velocity arrive as timestamped packets from several
sources per degree of freedom. At the simulation time each source keeps its newest packet that is not
in the future and not older than its age limit; live sources are averaged by confidence. A degree of
freedom is driven only while both its position and velocity are known. The law solves with the joint
inertia ``M`` and the held load (``qfrc_applied`` plus the joint loads of ordinary actuation) and adds its
clipped force to ``qfrc_actuator``. Constants ``sources`` and ``packets`` (per degree of freedom, of the
position stream); optional ``velocity_sources``, ``velocity_packets`` (default: the same),
``position_max_age``, ``velocity_max_age`` (seconds, per source), ``position_available``,
``velocity_available`` (per source), ``force_min``, ``force_max``. Inputs (``ImplicitPD(initial=...)``
and ``Solver.write``): packets ``pd_async_measurement_position_value``, ``_position_time``,
``_position_confidence``, ``_position_valid`` (nv, sources, packets) and the same four for ``velocity``;
per degree of freedom ``_target_qpos``, ``_target_qvel``, ``_kp``, ``_kd`` and ``_enabled``. State
``pd_async_measurement_position_held_value``, ``_position_held_time``, ``_position_held_confidence``
(nv, sources) and the same three for ``velocity`` (carried from step to step), the fused ``_qpos``,
``_qvel``, ``_qpos_valid``, ``_qvel_valid``, ``_force``, ``_unlimited_force`` and ``_started`` (false: no
source holds a packet yet, as after ``Solver.reset``).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.pd.pd_async_measurement.reference import History, Samples
from neuron_sim.actuation.wiring import chain, pd_law
from neuron_sim.actuation.wiring.implicit_pd_coupled import check_bounds

READS = ('M', 'qfrc_applied', 'time')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('sources', 'packets')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('velocity_sources', 'velocity_packets', 'position_max_age', 'velocity_max_age',
            'position_available', 'velocity_available', 'force_min', 'force_max')
INPUTS = tuple(f'{stream}_{field}' for stream in ('position', 'velocity')
               for field in ('value', 'time', 'confidence', 'valid')) + (
    'target_qpos', 'target_qvel', 'kp', 'kd', 'enabled')
# a source without a held packet holds the time -inf (the operator's "never"), so only a NaN there is a diverged state
INFINITE = ('position_held_time', 'velocity_held_time')
STREAMS = ('position', 'velocity')


def _sizes(constants, stream):
    if stream == 'position':
        return int(constants['sources']), int(constants['packets'])
    return (int(constants.get('velocity_sources', constants['sources'])),
            int(constants.get('velocity_packets', constants['packets'])))


def state(constants):
    fields = []
    for stream in STREAMS:
        sources, packets = _sizes(constants, stream)
        fields += [(f'{stream}_{field}', ('nv', sources, packets), 'bool' if field == 'valid' else 'real')
                   for field in ('value', 'time', 'confidence', 'valid')]
        fields += [(f'{stream}_held_{field}', ('nv', sources), 'real') for field in ('value', 'time', 'confidence')]
    return (*fields, *((field, ('nv',), 'real') for field in ('target_qpos', 'target_qvel', 'kp', 'kd')),
            ('enabled', ('nv',), 'bool'), ('qpos', ('nv',), 'real'), ('qvel', ('nv',), 'real'),
            ('qpos_valid', ('nv',), 'bool'), ('qvel_valid', ('nv',), 'bool'), ('force', ('nv',), 'real'),
            ('unlimited_force', ('nv',), 'real'), ('started', (1,), 'bool'))


def check(model, constants, nenv=None):
    """Refuse a model and constants the law cannot run with when the step is declared: hinge and slide joints
    only; at least one source and one packet per stream; ``position_max_age`` and ``velocity_max_age``
    nonnegative (+inf allowed) and ``position_available``, ``velocity_available`` scalar, per degree of freedom
    and source or per environment; ``force_min`` and ``force_max`` as ``implicit_pd_coupled.check_bounds``."""
    from neuron_sim.errors import OptionsError

    pd_law.joint_space(model, 'pd_async_measurement')
    for stream in STREAMS:
        if min(_sizes(constants, stream)) < 1:
            raise OptionsError('actuation Options.pd_law: pd_law pd_async_measurement needs at least one source and '
                               'one packet')
    # what the reference and the kernel's bind refuse at the step, refused here for every device (one message)
    name = 'pd_async_measurement'
    for stream in STREAMS:
        slots = (model.nv, _sizes(constants, stream)[0])
        chain.constant(name, f'{stream}_max_age', constants.get(f'{stream}_max_age', np.inf), slots,
                       nonnegative=True, infinite='+', env=nenv)
        chain.constant(name, f'{stream}_available', np.asarray(constants.get(f'{stream}_available', True), bool),
                       slots, env=nenv)
    check_bounds(name, constants, (model.nv,), nenv)


def apply(m, d, state, *, sources, packets, velocity_sources=None, velocity_packets=None, position_max_age=np.inf,
          velocity_max_age=np.inf, position_available=True, velocity_available=True, device='reference', **bounds):
    started = state['started'][:, :, None]
    limits = {'position': (position_max_age, position_available), 'velocity': (velocity_max_age, velocity_available)}
    samples, history = [], []
    for stream in STREAMS:
        max_age, available = limits[stream]
        samples.append(Samples(state[f'{stream}_value'], state[f'{stream}_time'], state[f'{stream}_confidence'],
                               state[f'{stream}_valid'], max_age, np.asarray(available, bool)))
        held_time = state[f'{stream}_held_time']
        history.append(History(np.where(started, state[f'{stream}_held_value'], 0).astype(held_time.dtype),
                               np.where(started, held_time, -np.inf).astype(held_time.dtype),
                               np.where(started, state[f'{stream}_held_confidence'], 0).astype(held_time.dtype)))
    result = ops.run('pd_async_measurement',
        pd_law.inertia(m, d), samples[0], samples[1], d.time, state['target_qpos'], state['target_qvel'],
        state['kp'], state['kd'], pd_law.held_load(d), pd_law.timestep(m, d), enabled=state['enabled'],
        state=tuple(history), device=device, **bounds)
    changed = {'qpos': result.qpos, 'qvel': result.qvel, 'qpos_valid': result.qpos_valid,
               'qvel_valid': result.qvel_valid, 'force': result.actuator_force,
               'unlimited_force': result.unlimited_force, 'started': np.ones_like(state['started'])}
    for stream, held in zip(STREAMS, result.state, strict=True):
        for field in ('value', 'time', 'confidence'):
            changed[f'{stream}_held_{field}'] = getattr(held, field)
    return {'qfrc_actuator': d.qfrc_actuator + result.actuator_force}, changed
