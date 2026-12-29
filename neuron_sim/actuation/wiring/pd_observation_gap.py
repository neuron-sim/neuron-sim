"""PD law ``pd_observation_gap``: coupled implicit joint PD that bridges missing joint observations.

Every joint is a hinge or a slide. The law observes the simulated joint position and velocity; a degree
of freedom marked missing gets no reading this step. Through ``max_age`` missed frames the law
extrapolates the last reading, beyond that it freezes the estimate and stops feedback on that degree of
freedom; after a gap it blends back to the readings over ``recovery_frames`` frames. It drives the
estimate with the joint inertia ``M`` and the held load (``qfrc_applied`` plus the joint loads of ordinary
actuation) and adds its clipped force to ``qfrc_actuator``. Constants ``max_age`` and ``recovery_frames``
(nonnegative integers, scalar or per degree of freedom); optional ``force_min``, ``force_max``. Inputs per
degree of freedom (``ImplicitPD(initial=...)`` and ``Solver.write``): ``pd_observation_gap_missing``,
``_target_qpos``, ``_target_qvel``, ``_kp`` and ``_kd``. State carried from step to step:
``pd_observation_gap_last_qpos``, ``_last_qvel`` (last readings), ``_age``, ``_elapsed``, ``_qpos``,
``_qvel`` (the estimate), ``_remaining`` and ``_started`` (false: nothing observed yet, as after
``Solver.reset``); further ``_observed``, ``_predicted``, ``_enabled``, ``_unlimited_force`` and ``_force``.
Frame counts are stored as 32-bit integers.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.pd.pd_observation_gap.reference import ObservationState
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('M', 'qpos', 'qfrc_applied')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('max_age', 'recovery_frames')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max')
INPUTS = ('missing', 'target_qpos', 'target_qvel', 'kp', 'kd')
HISTORY = ObservationState._fields


def state(constants):
    kinds = {'age': 'int', 'remaining': 'int'}
    return (('missing', ('nv',), 'bool'), *((field, ('nv',), 'real') for field in INPUTS[1:]),
            *((field, ('nv',), kinds.get(field, 'real')) for field in HISTORY), ('started', (1,), 'bool'),
            ('observed', ('nv',), 'bool'), ('predicted', ('nv',), 'bool'), ('enabled', ('nv',), 'bool'),
            ('unlimited_force', ('nv',), 'real'), ('force', ('nv',), 'real'))


def check(model, constants, nenv=None):
    pd_law.joint_space(model, 'pd_observation_gap')
    # what the reference refuses at the step, refused here for every device (the kernel's bind also refuses them)
    name = 'pd_observation_gap'
    for key in ('max_age', 'recovery_frames'):
        chain.integer(name, key, constants[key], (model.nv,), minimum=0, maximum=np.iinfo(np.int64).max, env=nenv)
    chain.ordered(name, 'force_min', constants.get('force_min', -np.inf), 'force_max',
                  constants.get('force_max', np.inf))


def apply(m, d, state, *, max_age, recovery_frames, device='reference', **optional):
    started = state['started']
    real = state['last_qpos'].dtype
    cold = {'age': -1}
    history = ObservationState(*(
        np.where(started, state[field], cold.get(field, 0)).astype(np.int64 if field in ('age', 'remaining') else real)
        for field in HISTORY))
    result = ops.run('pd_observation_gap',
        pd_law.inertia(m, d), d.qpos, d.qvel, state['target_qpos'], state['target_qvel'], state['kp'], state['kd'],
        pd_law.timestep(m, d), valid=~state['missing'], max_age=max_age, recovery_frames=recovery_frames,
        state=history, qfrc_applied=pd_law.held_load(d), device=device, **optional)
    changed = dict(zip(HISTORY, result.state, strict=True))
    changed.update({'started': np.ones_like(started), 'observed': result.valid, 'predicted': result.predicted,
                    'enabled': result.enabled, 'unlimited_force': result.unlimited_force,
                    'force': result.actuator_force})
    return {'qfrc_actuator': d.qfrc_actuator + result.actuator_force}, changed
