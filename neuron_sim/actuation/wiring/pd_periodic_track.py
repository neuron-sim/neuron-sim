"""PD law ``pd_periodic_track``: coupled implicit joint PD toward wrapped (periodic) joint targets.

Every joint is a hinge or a slide. Each step the law lifts the measured joint position and the target,
both read modulo the period, onto continuous turn counts kept from step to step, chooses the target
lift (the one nearest the measurement, or the continuous command plus a signed number of turns), and
drives on that error with the joint inertia ``M`` and the held load (``qfrc_applied`` plus the joint loads
of ordinary actuation); the clipped force is added to ``qfrc_actuator``. Optional constants ``period``
(default one turn in radians), ``force_min``, ``force_max``. Inputs per degree of freedom
(``ImplicitPD(initial=...)`` and ``Solver.write``): ``pd_periodic_track_target_qpos``, ``_target_qvel``,
``_kp``, ``_kd``, ``_enabled`` (false: no force), ``_shortest`` (true: nearest lift; false: the continuous
command plus ``_turns``) and ``_turns``. State carried from step to step: ``pd_periodic_track_measured_angle``,
``_measured_turns``, ``_measured_direction``, ``_command_angle``, ``_command_turns``,
``_command_direction``, ``_direction`` and ``_valid`` (false: the next step starts both phase streams
afresh, as after ``Solver.reset``); further ``_qpos`` (the lifted measurement), ``_target`` (the lifted
target), ``_target_turns``, ``_unlimited_force`` and ``_force``. Turns and directions are stored as 32-bit
integers.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.pd.pd_periodic_track.reference import History, Phase
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('M', 'qpos', 'qfrc_applied')
WRITES = ('qfrc_actuator',)
CONSTANTS = ()
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('period', 'force_min', 'force_max')
INPUTS = ('target_qpos', 'target_qvel', 'kp', 'kd', 'enabled', 'shortest', 'turns')
STREAMS = ('measured', 'command')


def state(constants):
    phases = tuple(item for stream in STREAMS for item in (
        (f'{stream}_angle', ('nv',), 'real'), (f'{stream}_turns', ('nv',), 'int'),
        (f'{stream}_direction', ('nv',), 'int')))
    return (*((field, ('nv',), 'real') for field in INPUTS[:4]), ('enabled', ('nv',), 'bool'),
            ('shortest', ('nv',), 'bool'), ('turns', ('nv',), 'int'), *phases, ('direction', ('nv',), 'int'),
            ('valid', ('nv',), 'bool'), ('qpos', ('nv',), 'real'), ('target', ('nv',), 'real'),
            ('target_turns', ('nv',), 'int'), ('unlimited_force', ('nv',), 'real'), ('force', ('nv',), 'real'))


def check(model, constants):
    pd_law.joint_space(model, 'pd_periodic_track')
    # what the reference refuses at the step, refused here for every device (the kernel's bind also refuses them)
    chain.values('pd_periodic_track', 'period', constants.get('period', 2 * np.pi), positive=True)
    chain.ordered('pd_periodic_track', 'force_min', constants.get('force_min', -np.inf), 'force_max',
                  constants.get('force_max', np.inf))


def apply(m, d, state, *, device='reference', **optional):
    phases = [Phase(state[f'{stream}_angle'], state[f'{stream}_turns'].astype(np.int64),
                    state[f'{stream}_direction'].astype(np.int8)) for stream in STREAMS]
    history = History(*phases, state['direction'].astype(np.int8), state['valid'])
    result = ops.run('pd_periodic_track',
        pd_law.inertia(m, d), d.qpos, d.qvel, state['target_qpos'], state['target_qvel'], state['kp'], state['kd'],
        pd_law.held_load(d), pd_law.timestep(m, d), history=history, shortest=state['shortest'],
        turns=state['turns'], enabled=state['enabled'], device=device, **optional)
    following = result.history
    changed = {'direction': following.direction, 'valid': following.valid, 'qpos': result.qpos,
               'target': result.target_qpos, 'target_turns': result.target_turns,
               'unlimited_force': result.unlimited_force, 'force': result.actuator_force}
    for stream, phase in zip(STREAMS, (following.measured, following.command), strict=True):
        changed.update({f'{stream}_angle': phase.angle, f'{stream}_turns': phase.turns,
                        f'{stream}_direction': phase.direction})
    return {'qfrc_actuator': d.qfrc_actuator + result.actuator_force}, changed
