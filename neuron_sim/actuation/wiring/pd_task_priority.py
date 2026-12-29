"""PD law ``pd_task_priority``: strict-priority stack of implicit task PDs on body origins, with joint force stops.

Constants ``bodies`` (the bodies whose origin positions form the task, three world axes each, in order)
and ``priority`` (integers per task coordinate, or broadcast to them; smaller runs first, equal ones
solve together). Each step the law takes the world Jacobians at the body origins and the inverse inertia
``mass_response`` of the implicit PD ports and solves one priority level after another; each later level
keeps the velocities the earlier ones reached, and a joint whose force reaches its bound stays locked for
the later levels. Its joint force is added to ``qfrc_actuator``; ordinary actuation and ``qfrc_applied``
are not part of its solve. Optional constants ``force_min``, ``force_max`` (joint force bounds containing
zero) and ``weight`` (per task coordinate). Inputs (``ImplicitPD(initial=...)`` and ``Solver.write``):
per task coordinate ``pd_task_priority_target_xpos``, ``_target_vel``, ``_kp``, ``_kd`` and ``_enabled``.
State ``pd_task_priority_velocity`` and ``_unmet`` (per task coordinate, at the end of the step),
``_layer_force`` and ``_layer_active`` (per task coordinate, the joint force and locked joints after its
level), ``_active`` (locked joints) and ``_force`` (its joint force).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('xpos', 'cdof', 'subtree_com')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('bodies', 'priority')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max', 'weight')
INPUTS = ('target_xpos', 'target_vel', 'kp', 'kd', 'enabled')


def state(constants):
    ntask = 3 * np.size(constants['bodies'])
    return (*((field, (ntask,), 'real') for field in INPUTS[:4]), ('enabled', (ntask,), 'bool'),
            ('velocity', (ntask,), 'real'), ('unmet', (ntask,), 'real'), ('layer_force', (ntask, 'nv'), 'real'),
            ('layer_active', (ntask, 'nv'), 'bool'), ('active', ('nv',), 'bool'), ('force', ('nv',), 'real'))


def check(model, constants, nenv=None):
    from neuron_sim.errors import OptionsError

    bodies = pd_law.check_body_list(model, 'pd_task_priority', constants['bodies'])
    priority = np.asarray(constants['priority'])
    if priority.dtype.kind not in 'iu' or priority.ndim > 1 or priority.size not in (1, 3 * bodies.size):
        raise OptionsError('actuation Options.pd_law: pd_law pd_task_priority needs integer priorities, one or one '
                           'per task coordinate')
    # what the reference refuses at the step, refused here for every device (pd_task_priority/reference.py:112-124)
    name = 'pd_task_priority'
    chain.constant(name, 'weight', constants.get('weight', 1), (3 * bodies.size,), nonnegative=True, env=nenv)
    low, high = (chain.constant(name, key, constants.get(key, default), (model.nv,), infinite=sign, env=nenv)
                 for key, default, sign in (('force_min', -np.inf, '-'), ('force_max', np.inf, '+')))
    chain.bracket(name, 'force_min', low, 'force_max', high, zero=True)


def apply(m, d, state, *, bodies, priority, device='reference', **optional):
    bodies = np.reshape(bodies, (-1,))
    jacp = pd_law.jacobian(m, d, bodies)[..., :3]
    jac = jacp.transpose(0, 1, 3, 2).reshape(d.nenv, 3 * bodies.size, m.nv)
    result = ops.run('pd_task_priority',
        d.mass_response, jac, priority, d.xpos[:, bodies].reshape(d.nenv, -1), d.qvel, state['target_xpos'],
        state['target_vel'], state['kp'], state['kd'], pd_law.timestep(m, d), enabled=state['enabled'],
        device=device, **optional)
    return ({'qfrc_actuator': d.qfrc_actuator + result.qfrc_actuator},
            {'velocity': result.velocity, 'unmet': result.unmet, 'layer_force': result.layer_force,
             'layer_active': result.layer_active, 'active': result.active, 'force': result.qfrc_actuator})
