"""PD law ``pd_stopping_envelope``: joint targets kept inside what each joint can still brake for, then coupled PD.

Every joint is a hinge or a slide. Each step the law reserves, per degree of freedom, the distance the
joint needs to stop toward each end of its travel with the given braking, clips the position target to
the travel and the velocity target to the speeds it can still stop from (and to the optional velocity
bounds), then drives toward the shaped targets with the joint inertia ``M`` and the held load
(``qfrc_applied`` plus the joint loads of ordinary actuation) and adds its clipped force to
``qfrc_actuator``. Constants ``lower``, ``upper`` (travel) and ``brake_lower``, ``brake_upper`` (braking
toward each end, nonnegative), scalar or per degree of freedom; optional ``velocity_min``,
``velocity_max``, ``force_min``, ``force_max`` and ``no_response`` (per degree of freedom: the law holds
that degree of freedom out of its solve). Inputs per degree of freedom (``ImplicitPD(initial=...)`` and
``Solver.write``): ``pd_stopping_envelope_target_qpos``, ``_target_qvel``, ``_kp``, ``_kd`` and ``_enabled``
(false: no force). State ``pd_stopping_envelope_stopping_lower``, ``_stopping_upper`` (stopping
distances), ``_velocity_low``, ``_velocity_high`` (the allowed velocity interval), ``_shaped_qpos``,
``_shaped_qvel``, ``_limited``, ``_infeasible`` and ``_force``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('M', 'qpos', 'qfrc_applied')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('lower', 'upper', 'brake_lower', 'brake_upper')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('velocity_min', 'velocity_max', 'force_min', 'force_max', 'no_response')
INPUTS = ('target_qpos', 'target_qvel', 'kp', 'kd', 'enabled')
SHAPED = ('stopping_lower', 'stopping_upper', 'velocity_low', 'velocity_high', 'shaped_qpos', 'shaped_qvel')


def state(constants):
    return (*((field, ('nv',), 'real') for field in INPUTS[:4]), ('enabled', ('nv',), 'bool'),
            *((field, ('nv',), 'real') for field in SHAPED), ('limited', ('nv',), 'bool'),
            ('infeasible', ('nv',), 'bool'), ('force', ('nv',), 'real'))


def check(model, constants, nenv=None):
    pd_law.joint_space(model, 'pd_stopping_envelope')
    # what the reference refuses at the step, refused here for every device (pd_stopping_envelope/reference.py:57-67 and
    # implicit_pd_coupled/reference.py:44; NaN force limits pass there; their shape is left to the step)
    name, shape = 'pd_stopping_envelope', (model.nv,)
    chain.boolean(name, 'no_response', constants.get('no_response', False))
    lower, upper = (chain.constant(name, key, constants[key], shape, env=nenv) for key in ('lower', 'upper'))
    chain.ordered(name, 'lower', lower, 'upper', upper)
    for key in ('brake_lower', 'brake_upper'):
        chain.constant(name, key, constants[key], shape, nonnegative=True, env=nenv)
    low, high = (chain.constant(name, key, constants.get(key, default), shape, infinite='+-', env=nenv)
                 for key, default in (('velocity_min', -np.inf), ('velocity_max', np.inf)))
    chain.bracket(name, 'velocity_min', low, 'velocity_max', high)
    chain.ordered(name, 'force_min', constants.get('force_min', -np.inf), 'force_max',
                  constants.get('force_max', np.inf))


def apply(m, d, state, *, lower, upper, brake_lower, brake_upper, device='reference', **optional):
    result = ops.run('pd_stopping_envelope',
        pd_law.inertia(m, d), d.qpos, d.qvel, state['target_qpos'], state['target_qvel'], state['kp'], state['kd'],
        pd_law.held_load(d), pd_law.timestep(m, d), lower, upper, brake_lower, brake_upper,
        enabled=state['enabled'], device=device, **optional)
    changed = dict(zip(SHAPED, result[:6], strict=True))
    changed.update(limited=result.limited, infeasible=result.infeasible, force=result.actuator_force)
    return {'qfrc_actuator': d.qfrc_actuator + result.actuator_force}, changed
