"""PD law ``pd_encoder_unwrap``: coupled implicit joint PD on unwrapped modulo encoder counts.

Every joint is a hinge or a slide; each degree of freedom has a modulo encoder. Each step the law
unwraps the raw counts into joint angle and rate, keeping turns between readings, and drives with the
joint inertia ``M`` and the held load (``qfrc_applied`` plus the joint loads of ordinary actuation) on
that measurement; a degree of freedom is driven only while its velocity reading is fresh. The clipped
force is added to ``qfrc_actuator``. Constants ``modulus``, ``direction``, ``zero`` (initial zero code),
``speed_min``, ``speed_max`` (joint turns per second); optional ``force_min``, ``force_max``. Inputs per
degree of freedom (``ImplicitPD(initial=...)`` and ``Solver.write``): ``pd_encoder_unwrap_count`` (raw
code), ``_missing``, ``_rezero`` (set it back to false after one step), ``_target_qpos``,
``_target_qvel``, ``_kp``, ``_kd``, ``_enabled``, and per environment ``_time`` (seconds; a reading is
new when its time increases). State carried from step to step: ``pd_encoder_unwrap_last_count``,
``_turns``, ``_origin``, ``_last_time``, ``_anchored``, ``_lost`` and ``_started`` (false: no reading
yet, as after ``Solver.reset``); further ``_qpos``, ``_qvel``, ``_position_valid``,
``_velocity_valid``, ``_ambiguous``, ``_infeasible``, ``_unlimited_force`` and ``_force``. Counts and
turns are stored as 32-bit integers.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.pd.pd_encoder_unwrap.reference import EncoderState
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('M', 'qfrc_applied')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('modulus', 'direction', 'zero', 'speed_min', 'speed_max')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max')
INPUTS = ('count', 'time', 'missing', 'rezero', 'target_qpos', 'target_qvel', 'kp', 'kd', 'enabled')


def state(constants):
    return (('count', ('nv',), 'int'), ('time', (1,), 'real'), ('missing', ('nv',), 'bool'),
            ('rezero', ('nv',), 'bool'), *((field, ('nv',), 'real') for field in INPUTS[4:8]),
            ('enabled', ('nv',), 'bool'), ('last_count', ('nv',), 'int'), ('turns', ('nv',), 'int'),
            ('origin', ('nv',), 'int'), ('last_time', ('nv',), 'real'), ('anchored', ('nv',), 'bool'),
            ('lost', ('nv',), 'bool'), ('started', (1,), 'bool'), ('qpos', ('nv',), 'real'),
            ('qvel', ('nv',), 'real'), ('position_valid', ('nv',), 'bool'), ('velocity_valid', ('nv',), 'bool'),
            ('ambiguous', ('nv',), 'bool'), ('infeasible', ('nv',), 'bool'), ('unlimited_force', ('nv',), 'real'),
            ('force', ('nv',), 'real'))


def check(model, constants, nenv=None, dtype=np.float32):
    pd_law.joint_space(model, 'pd_encoder_unwrap')
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses them too,
    # with other messages)
    name = 'pd_encoder_unwrap'
    shape = (model.nv,)
    exact = 2 ** np.finfo(dtype).nmant
    modulus = chain.integer(name, 'modulus', constants['modulus'], shape, minimum=2, maximum=exact, env=nenv)
    zero = chain.integer(name, 'zero', constants['zero'], shape, minimum=0, env=nenv)
    if np.any(zero >= modulus):
        chain.refuse(name, 'constant zero must be a code below modulus')
    direction = chain.integer(name, 'direction', constants['direction'], shape, env=nenv)
    if np.any((direction != 1) & (direction != -1)):
        chain.refuse(name, 'constant direction must be +1 or -1')
    speed_min = chain.constant(name, 'speed_min', constants['speed_min'], shape, env=nenv)
    speed_max = chain.constant(name, 'speed_max', constants['speed_max'], shape, env=nenv)
    chain.bracket(name, 'speed_min', speed_min, 'speed_max', speed_max)
    chain.ordered(name, 'force_min', constants.get('force_min', -np.inf), 'force_max',
                  constants.get('force_max', np.inf))


def apply(m, d, state, *, modulus, direction, zero, speed_min, speed_max, force_min=-np.inf, force_max=np.inf,
          device='reference'):
    started = state['started']
    shape = state['count'].shape
    origin = np.where(started, state['origin'], np.broadcast_to(np.asarray(zero, dtype=np.int64), shape))
    history = EncoderState(np.where(started, state['last_count'], 0).astype(np.int64),
                           np.where(started, state['turns'], 0).astype(np.int64), origin.astype(np.int64),
                           np.where(started, state['last_time'], 0).astype(state['last_time'].dtype),
                           started & state['anchored'], started & state['lost'])
    result = ops.run('pd_encoder_unwrap',
        state['count'], state['time'][:, 0], modulus, direction, zero, speed_min, speed_max,
        inertia=pd_law.inertia(m, d), target_qpos=state['target_qpos'], target_qvel=state['target_qvel'],
        kp=state['kp'], kd=state['kd'], qfrc_applied=pd_law.held_load(d), timestep=pd_law.timestep(m, d),
        force_min=force_min, force_max=force_max, state=history, missing=state['missing'],
        rezero=state['rezero'], enabled=state['enabled'], device=device)
    changed = {'last_count': result.state.count, 'turns': result.state.turns, 'origin': result.state.zero,
               'last_time': result.state.time, 'anchored': result.state.valid, 'lost': result.state.lost,
               'started': np.ones_like(started), 'qpos': result.qpos, 'qvel': result.qvel,
               'position_valid': result.position_valid, 'velocity_valid': result.velocity_valid,
               'ambiguous': result.ambiguous, 'infeasible': result.infeasible,
               'unlimited_force': result.unlimited_force, 'force': result.actuator_force}
    return {'qfrc_actuator': d.qfrc_actuator + result.actuator_force}, changed
