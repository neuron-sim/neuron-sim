"""PD law ``trajectory_implicit_pd``: track a shared Hermite keyframe trajectory with coupled implicit PD.

Every joint is a hinge or a slide. Constants ``key_time`` (nkey,), ``key_qpos`` and ``key_qvel``
(nkey, nv), ``kp`` and ``kd`` (scalar or per degree of freedom); optional ``force_min``, ``force_max``
and ``enabled``. Each step the trajectory is sampled at the simulation time, and the law solves with
the joint inertia ``M`` and the held load (``qfrc_applied`` plus the joint loads of ordinary actuation);
its force, inertia feedforward included, is added to ``qfrc_actuator``. State
``trajectory_implicit_pd_target_qpos``, ``_target_qvel``, ``_target_qacc`` and ``_force``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('M', 'qpos', 'qfrc_applied', 'time')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('key_time', 'key_qpos', 'key_qvel', 'kp', 'kd')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max', 'enabled')


def state(constants):
    return tuple((field, ('nv',), 'real') for field in ('target_qpos', 'target_qvel', 'target_qacc', 'force'))


def _per_dof(name, key, value, nv, nenv, dtype):
    """Constant ``key`` in the Sim's precision, refused when it does not broadcast to (nv,) with an optional
    environment axis; its values are not checked here (NaN passes the reference's comparisons)."""
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        chain.refuse(name, f'constant {key} must be a float or float array, got {value!r}')
    chain.constant(name, key, np.zeros(array.shape), (nv,), env=nenv)  # its shape only
    with np.errstate(over='ignore'):
        return array.astype(np.float32 if dtype is None else dtype)


def check(model, constants, nenv=None, dtype=None):
    name, nv = 'trajectory_implicit_pd', model.nv
    pd_law.joint_space(model, name)
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses them too)
    key_time = chain.values(name, 'key_time', constants['key_time'])
    if key_time.ndim != 1:
        chain.refuse(name, f'constant key_time must be a (nkey,) array, got shape {key_time.shape}')
    chain.increasing(name, 'key_time', key_time)
    for key in ('key_qpos', 'key_qvel'):
        if np.shape(constants[key]) != (key_time.size, nv):
            chain.refuse(name, f'constant {key} must have shape (nkey, nv) = {(key_time.size, nv)}, got shape '
                               f'{np.shape(constants[key])}')
    for key in ('kp', 'kd'):
        gain = _per_dof(name, key, constants[key], nv, nenv, dtype)
        if np.any(gain < 0):
            chain.refuse(name, f'constant {key} must not be negative, got {gain[gain < 0].flat[0]!r}')
    force_min, force_max = (_per_dof(name, key, constants.get(key, default), nv, nenv, dtype)
                            for key, default in (('force_min', -np.inf), ('force_max', np.inf)))
    chain.ordered(name, 'force_min', force_min, 'force_max', force_max)
    _per_dof(name, 'enabled', constants.get('enabled', True), nv, nenv, dtype)


def apply(m, d, state, *, key_time, key_qpos, key_qvel, kp, kd, device='reference', **optional):
    target_qpos, target_qvel, target_qacc, _, force, _ = ops.run('trajectory_implicit_pd',
        pd_law.inertia(m, d), d.qpos, d.qvel, d.time, key_time, key_qpos, key_qvel, kp, kd,
        pd_law.timestep(m, d), qfrc_applied=pd_law.held_load(d), device=device, **optional)
    return ({'qfrc_actuator': d.qfrc_actuator + force},
            {'target_qpos': target_qpos, 'target_qvel': target_qvel, 'target_qacc': target_qacc, 'force': force})
