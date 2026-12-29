"""PD law ``pd_bimanual``: implicit PD of two bodies on their common and relative pose, in world axes.

Constant ``bodies``: the two bodies (left, right) whose origin poses are driven. Each step the law takes
both world Jacobians at the body origins and the inverse inertia ``mass_response`` of the implicit PD
ports, solves the common task (mean) and the relative task (right minus left) together, and adds the
joint force of the submitted endpoint wrenches to ``qfrc_actuator``. Optional constants ``force_min``,
``force_max`` (task wrench bounds, (2, 6)), ``weight`` (2), ``offset`` (2, 3, a local point per body) and
``endpoint_enabled`` (2). Inputs per body (``ImplicitPD(initial=...)`` and ``Solver.write``):
``pd_bimanual_target_xpos``, ``_target_xquat`` (unit wxyz quaternions; give them before the first step),
``_target_vel`` (world twist), and per task (common, relative) ``_kp``, ``_kd`` (2, 6) and ``_enabled``
(2). State ``pd_bimanual_error``, ``_feedback``, ``_endpoint_force``, ``_force`` (its joint force) and
``_valid``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law
from neuron_sim.actuation.wiring.implicit_pd_coupled import shaped

READS = ('xpos', 'xquat', 'cdof', 'subtree_com')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('bodies',)
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max', 'weight', 'offset', 'endpoint_enabled')
INPUTS = ('target_xpos', 'target_xquat', 'target_vel', 'kp', 'kd', 'enabled')


def state(constants):
    return (('target_xpos', (2, 3), 'real'), ('target_xquat', (2, 4), 'real'), ('target_vel', (2, 6), 'real'),
            ('kp', (2, 6), 'real'), ('kd', (2, 6), 'real'), ('enabled', (2,), 'bool'),
            ('error', (2, 6), 'real'), ('feedback', (2, 6), 'real'), ('endpoint_force', (2, 6), 'real'),
            ('force', ('nv',), 'real'), ('valid', (2, 6), 'bool'))


def check(model, constants, nenv=None):
    pd_law.check_bodies(model, 'pd_bimanual', constants['bodies'], 2)
    # what the reference refuses at the step, refused here for every device (the kernel does not check them;
    # pd_bimanual/reference.py:60-78: weight and endpoint_enabled broadcast to (nenv, 2), offset to (nenv, 2, 3), the
    # task wrench bounds to (nenv, 2, 6))
    name = 'pd_bimanual'
    chain.constant(name, 'weight', constants.get('weight', 1), (2,), nonnegative=True, env=nenv)
    chain.constant(name, 'offset', constants.get('offset', 0), (2, 3), env=nenv)
    enabled = constants.get('endpoint_enabled', 1)
    if not np.isin(np.asarray(enabled), [0, 1]).all():
        chain.refuse(name, 'constant endpoint_enabled must be a binary mask (0 or 1)')
    chain.constant(name, 'endpoint_enabled', enabled, (2,), env=nenv)
    lower, upper = (shaped(name, key, constants.get(key, default), (2, 6), nenv)
                    for key, default in (('force_min', -np.inf), ('force_max', np.inf)))
    chain.bracket(name, 'force_min', lower, 'force_max', upper, feasible=True)


def apply(m, d, state, *, bodies, device='reference', **optional):
    result = ops.run('pd_bimanual',
        d.xpos[:, bodies], d.xquat[:, bodies], pd_law.jacobian(m, d, bodies), d.qvel, d.mass_response,
        state['target_xpos'], state['target_xquat'], state['target_vel'], state['kp'], state['kd'],
        pd_law.timestep(m, d), enabled=state['enabled'], device=device, **optional)
    return ({'qfrc_actuator': d.qfrc_actuator + result.qfrc_actuator},
            {'error': result.error, 'feedback': result.feedback, 'endpoint_force': result.endpoint_force,
             'force': result.qfrc_actuator, 'valid': result.valid})
