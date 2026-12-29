"""PD law ``pd_trajectory_clock``: pausable, variable-speed playback of a Hermite keyframe trajectory, tracked by PD.

Every joint is a hinge or a slide. Each environment has a playback clock. Each step the clock advances
by the playback rate, which approaches the commanded speed at ``slew`` units per second, stops at once
while paused and stops at the last key; the trajectory is sampled at the clock, and the law solves
coupled implicit PD toward it with the joint inertia ``M`` and the held load (``qfrc_applied`` plus the
joint loads of ordinary actuation). Its force is added to ``qfrc_actuator``. Constants ``key_time``
(nkey,), ``key_qpos`` and ``key_qvel`` (nkey, nv), ``kp`` and ``kd`` (scalar or per degree of freedom);
optional ``slew``, ``force_min``, ``force_max`` and ``enabled``. Inputs per environment
(``ImplicitPD(initial=...)`` and ``Solver.write``): ``pd_trajectory_clock_speed`` (nonnegative; zero
holds the clock) and ``_pause``. State carried from step to step: ``pd_trajectory_clock_time`` (physical
time since the clock started), ``_target_time`` (the clock), ``_rate``, ``_paused`` and ``_started``
(false: the clock starts at rest at the first key, as after ``Solver.reset``); further
``_target_qpos``, ``_target_qvel``, ``_unlimited_force`` and ``_force``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.pd.pd_trajectory_clock.reference import ClockState
from neuron_sim.actuation.wiring import chain, pd_law
from neuron_sim.actuation.wiring.implicit_pd_coupled import check_bounds

READS = ('M', 'qpos', 'qfrc_applied')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('key_time', 'key_qpos', 'key_qvel', 'kp', 'kd')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('slew', 'force_min', 'force_max', 'enabled')
INPUTS = ('speed', 'pause')
CLOCK = ('time', 'target_time', 'rate', 'paused')


def state(constants):
    return (('speed', (1,), 'real'), ('pause', (1,), 'bool'), ('time', (1,), 'real'), ('target_time', (1,), 'real'),
            ('rate', (1,), 'real'), ('paused', (1,), 'bool'), ('started', (1,), 'bool'),
            ('target_qpos', ('nv',), 'real'), ('target_qvel', ('nv',), 'real'), ('unlimited_force', ('nv',), 'real'),
            ('force', ('nv',), 'real'))


def check(model, constants, nenv=None):
    pd_law.joint_space(model, 'pd_trajectory_clock')
    # what the reference refuses at the step, refused here for every device (pd_trajectory_clock/reference.py:46-63 and
    # implicit_pd_coupled/reference.py:38-45: the force limits broadcast to (nenv, nv); NaN gains and force limits
    # pass there; the shape of the gains is left to the step)
    name = 'pd_trajectory_clock'
    key_time = chain.values(name, 'key_time', constants['key_time'])
    if key_time.ndim != 1:
        chain.refuse(name, f'constant key_time must be a vector of key times, got shape {key_time.shape}')
    chain.increasing(name, 'key_time', key_time)
    for key in ('key_qpos', 'key_qvel'):
        if np.shape(constants[key]) != (key_time.size, model.nv):
            chain.refuse(name, f'constant {key} must have shape {(key_time.size, model.nv)} (one row per key time), '
                               f'got shape {np.shape(constants[key])}')
    chain.constant(name, 'slew', constants.get('slew', 1), (), positive=True, env=nenv)
    for key in ('kp', 'kd'):
        gain = np.asarray(constants[key], dtype=np.float64)
        if np.any(gain < 0):
            chain.refuse(name, f'constant {key} must be nonnegative, got {gain[gain < 0].flat[0]!r}')
    check_bounds(name, constants, (model.nv,), nenv)


def apply(m, d, state, *, key_time, key_qpos, key_qvel, kp, kd, device='reference', **optional):
    started = state['started'][:, 0]
    first = np.asarray(key_time, dtype=d.qvel.dtype)[0]
    clock = ClockState(np.where(started, state['time'][:, 0], 0),
                       np.where(started, state['target_time'][:, 0], first),
                       np.where(started, state['rate'][:, 0], 0), started & state['paused'][:, 0])
    result = ops.run('pd_trajectory_clock',
        pd_law.inertia(m, d), d.qpos, d.qvel, key_time, key_qpos, key_qvel, kp, kd, pd_law.timestep(m, d),
        state=clock, pause=state['pause'][:, 0], speed=state['speed'][:, 0], qfrc_applied=pd_law.held_load(d),
        device=device, **optional)
    changed = {field: getattr(result.state, field)[:, None] for field in CLOCK}
    changed.update(started=np.ones_like(state['started']), target_qpos=result.target_qpos,
                   target_qvel=result.target_qvel, unlimited_force=result.unlimited_force,
                   force=result.actuator_force)
    return {'qfrc_actuator': d.qfrc_actuator + result.actuator_force}, changed
