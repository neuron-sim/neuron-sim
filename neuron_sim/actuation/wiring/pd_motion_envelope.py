"""PD law ``pd_motion_envelope``: joint travel planned inside a motion envelope, then coupled implicit PD.

Every joint is a hinge or a slide. Each step the law projects the desired joint position and velocity
onto what the bounds allow from the measured state and from the last submitted target pair (position
and velocity bounds, acceleration bounds, and rates of change of the targets), then drives toward that
target with the joint inertia ``M`` and the held load (``qfrc_applied`` plus the joint loads of ordinary
actuation) and adds its clipped force to ``qfrc_actuator``. Constants ``lower``, ``upper``,
``velocity_min``, ``velocity_max``, ``acceleration_min``, ``acceleration_max``, ``position_rate`` and
``velocity_rate`` (finite, scalar or per degree of freedom); optional ``position_weight``,
``velocity_weight``, ``force_min``, ``force_max``. Inputs per degree of freedom (``ImplicitPD(initial=...)``
and ``Solver.write``): ``pd_motion_envelope_desired_qpos``, ``_desired_qvel``, ``_kp`` and ``_kd``. State
carried from step to step: ``pd_motion_envelope_previous_qpos`` and ``_previous_qvel`` (the last submitted
targets; the first step's rate bounds count from their initial values, zero unless given in
``ImplicitPD(initial=...)``); further ``_feasible`` (false: the bounds do not meet and the previous targets
are held), ``_target_qpos``, ``_target_qvel``, ``_unlimited_force`` and ``_force``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('M', 'qpos', 'qfrc_applied')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('lower', 'upper', 'velocity_min', 'velocity_max', 'acceleration_min', 'acceleration_max',
             'position_rate', 'velocity_rate')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('position_weight', 'velocity_weight', 'force_min', 'force_max')
INPUTS = ('desired_qpos', 'desired_qvel', 'kp', 'kd')


def state(constants):
    return (*((field, ('nv',), 'real') for field in INPUTS), ('previous_qpos', ('nv',), 'real'),
            ('previous_qvel', ('nv',), 'real'), ('feasible', ('nv',), 'bool'), ('target_qpos', ('nv',), 'real'),
            ('target_qvel', ('nv',), 'real'), ('unlimited_force', ('nv',), 'real'), ('force', ('nv',), 'real'))


def check(model, constants, nenv=None):
    pd_law.joint_space(model, 'pd_motion_envelope')
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses them too,
    # with other messages)
    name = 'pd_motion_envelope'
    shape = (model.nv,)
    fields = {key: chain.constant(name, key, constants[key], shape, env=nenv) for key in CONSTANTS[:6]}
    for low, high in (('lower', 'upper'), ('velocity_min', 'velocity_max'), ('acceleration_min', 'acceleration_max')):
        chain.ordered(name, low, fields[low], high, fields[high])
    for key in ('position_rate', 'velocity_rate'):
        chain.constant(name, key, constants[key], shape, nonnegative=True, env=nenv)
    weights = [chain.constant(name, key, constants.get(key, 1), shape, nonnegative=True, env=nenv)
               for key in ('position_weight', 'velocity_weight')]
    if np.any((weights[0].astype(np.float32) == 0) & (weights[1].astype(np.float32) == 0)):
        chain.refuse(name, 'constants position_weight and velocity_weight must not both be zero')
    chain.ordered(name, 'force_min', constants.get('force_min', -np.inf), 'force_max',
                  constants.get('force_max', np.inf))


def apply(m, d, state, *, lower, upper, velocity_min, velocity_max, acceleration_min, acceleration_max,
          position_rate, velocity_rate, device='reference', **optional):
    result = ops.run('pd_motion_envelope',
        pd_law.inertia(m, d), d.qpos, d.qvel, state['desired_qpos'], state['desired_qvel'], state['previous_qpos'],
        state['previous_qvel'], state['kp'], state['kd'], pd_law.timestep(m, d), lower, upper, velocity_min,
        velocity_max, acceleration_min, acceleration_max, position_rate, velocity_rate,
        qfrc_applied=pd_law.held_load(d), device=device, **optional)
    previous_qpos, previous_qvel = result.history
    changed = {'previous_qpos': previous_qpos, 'previous_qvel': previous_qvel, 'feasible': result.feasible,
               'target_qpos': result.target_qpos, 'target_qvel': result.target_qvel,
               'unlimited_force': result.unlimited_force, 'force': result.actuator_force}
    return {'qfrc_actuator': d.qfrc_actuator + result.actuator_force}, changed
