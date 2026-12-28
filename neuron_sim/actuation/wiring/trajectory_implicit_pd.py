"""PD law ``trajectory_implicit_pd``: track a shared Hermite keyframe trajectory with coupled implicit PD.

Every joint is a hinge or a slide. Constants ``key_time`` (nkey,), ``key_qpos`` and ``key_qvel``
(nkey, nv), ``kp`` and ``kd`` (scalar or per degree of freedom); optional ``force_min``, ``force_max``
and ``enabled``. Each step the trajectory is sampled at the simulation time, and the law solves with
the joint inertia ``M`` and the held load (``qfrc_applied`` plus the joint loads of ordinary actuation);
its force, inertia feedforward included, is added to ``qfrc_actuator``. State
``trajectory_implicit_pd_target_qpos``, ``_target_qvel``, ``_target_qacc`` and ``_force``.
"""

from neuron_sim import ops
from neuron_sim.actuation.wiring import pd_law

READS = ('M', 'qpos', 'qfrc_applied', 'time')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('key_time', 'key_qpos', 'key_qvel', 'kp', 'kd')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max', 'enabled')


def state(constants):
    return tuple((field, ('nv',), 'real') for field in ('target_qpos', 'target_qvel', 'target_qacc', 'force'))


def check(model, constants):
    pd_law.joint_space(model, 'trajectory_implicit_pd')


def apply(m, d, state, *, key_time, key_qpos, key_qvel, kp, kd, device='reference', **optional):
    target_qpos, target_qvel, target_qacc, _, force, _ = ops.run('trajectory_implicit_pd',
        pd_law.inertia(m, d), d.qpos, d.qvel, d.time, key_time, key_qpos, key_qvel, kp, kd,
        pd_law.timestep(m, d), qfrc_applied=pd_law.held_load(d), device=device, **optional)
    return ({'qfrc_actuator': d.qfrc_actuator + force},
            {'target_qpos': target_qpos, 'target_qvel': target_qvel, 'target_qacc': target_qacc, 'force': force})
