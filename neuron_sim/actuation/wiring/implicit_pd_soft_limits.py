"""PD law ``implicit_pd_soft_limits``: coupled implicit joint PD solved together with soft joint stops.

Every joint is a hinge or a slide. The stops are the law's own unilateral spring-dampers at ``lower``
and ``upper`` (constants, scalar or per degree of freedom, with ``limit_kp`` and ``limit_kd``); a joint
range of the model is still enforced by the constraint solver. The law solves with the joint inertia
``M`` and the held load (``qfrc_applied`` plus the joint loads of ordinary actuation) and adds the drive
force and the stop force to ``qfrc_actuator``. Optional constants ``force_min``, ``force_max``,
``limited`` (boolean per degree of freedom) and ``iterations``. Inputs per degree of freedom
(``ImplicitPD(initial=...)`` and ``Solver.write``): ``implicit_pd_soft_limits_target_qpos``,
``_target_qvel``, ``_kp``, ``_kd`` and ``_enabled`` (false: no drive force). State
``implicit_pd_soft_limits_force``, ``_limit_force`` and ``_active`` (-1 lower stop, +1 upper stop).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('M', 'qpos', 'qfrc_applied')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('lower', 'upper', 'limit_kp', 'limit_kd')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max', 'limited', 'iterations')
INPUTS = ('target_qpos', 'target_qvel', 'kp', 'kd', 'enabled')


def state(constants):
    return (('target_qpos', ('nv',), 'real'), ('target_qvel', ('nv',), 'real'), ('kp', ('nv',), 'real'),
            ('kd', ('nv',), 'real'), ('enabled', ('nv',), 'bool'), ('force', ('nv',), 'real'),
            ('limit_force', ('nv',), 'real'), ('active', ('nv',), 'int'))


def check(model, constants, nenv=None):
    """Refuse a model and constants the law cannot run with when the step is declared: hinge and slide joints
    only; each constant scalar, per degree of freedom or per environment, with ``lower <= upper``,
    ``force_min <= force_max`` (infinite bounds allowed), ``limit_kp`` and ``limit_kd`` nonnegative, boolean
    ``limited`` and a positive integer ``iterations``."""
    pd_law.joint_space(model, 'implicit_pd_soft_limits')
    # what the reference and the kernel's bind refuse at the step, refused here for every device (one message)
    name, shape = 'implicit_pd_soft_limits', (model.nv,)
    chain.count(name, 'iterations', constants.get('iterations', 3))
    chain.constant(name, 'limited', chain.boolean(name, 'limited', constants.get('limited', True)), shape, env=nenv)
    for key in ('limit_kp', 'limit_kd'):
        chain.constant(name, key, constants[key], shape, nonnegative=True, infinite='+', env=nenv)
    defaults = {'force_min': -np.inf, 'force_max': np.inf}
    for low, high in (('lower', 'upper'), ('force_min', 'force_max')):
        bounds = [chain.constant(name, key, constants[key] if key in constants else defaults[key], shape,
                                 infinite=('+', '-'), env=nenv) for key in (low, high)]
        chain.bracket(name, low, bounds[0], high, bounds[1])


def apply(m, d, state, *, lower, upper, limit_kp, limit_kd, device='reference', **optional):
    result = ops.run('implicit_pd_soft_limits',
        pd_law.inertia(m, d), d.qpos, d.qvel, state['target_qpos'], state['target_qvel'], state['kp'],
        state['kd'], pd_law.held_load(d), pd_law.timestep(m, d), lower, upper, limit_kp, limit_kd,
        enabled=state['enabled'], device=device, **optional)
    return ({'qfrc_actuator': d.qfrc_actuator + result.actuator_force + result.limit_force},
            {'force': result.actuator_force, 'limit_force': result.limit_force, 'active': result.active})
