"""PD law ``pd_nullspace``: implicit task PD of body origins first, joint posture PD in the task null space.

Every joint is a hinge or a slide. Constant ``bodies``: the bodies whose origin positions form the task,
three world axes each, in order. Each step the law takes the world Jacobians at the body origins and the
joint inertia ``M``, solves the task implicitly, then a joint posture PD whose force is projected so that
it does not disturb the task, clips the sum once and adds it to ``qfrc_actuator``. Ordinary actuation and
``qfrc_applied`` are not part of its solve. Optional constants ``force_min``, ``force_max`` (joint force
bounds) and ``fixed`` (degrees of freedom held still by the law). Inputs (``ImplicitPD(initial=...)``
and ``Solver.write``): per task coordinate ``pd_nullspace_target_xpos``, ``_target_vel``, ``_kp``, ``_kd``,
and per degree of freedom ``_ref_qpos``, ``_posture_kp``, ``_posture_kd``. State ``pd_nullspace_task_force``,
``_valid`` (per task coordinate), ``_primary``, ``_secondary`` (task and posture joint forces before the
clip) and ``_force`` (its submitted joint force).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('M', 'qpos', 'xpos', 'cdof', 'subtree_com')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('bodies',)
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max', 'fixed')
INPUTS = ('target_xpos', 'target_vel', 'kp', 'kd', 'ref_qpos', 'posture_kp', 'posture_kd')


def state(constants):
    ntask = 3 * np.size(constants['bodies'])
    return (*((field, (ntask,), 'real') for field in INPUTS[:4]), *((field, ('nv',), 'real') for field in INPUTS[4:]),
            ('task_force', (ntask,), 'real'), ('valid', (ntask,), 'bool'), ('primary', ('nv',), 'real'),
            ('secondary', ('nv',), 'real'), ('force', ('nv',), 'real'))


def check(model, constants):
    pd_law.joint_space(model, 'pd_nullspace')
    pd_law.check_body_list(model, 'pd_nullspace', constants['bodies'])
    # what the reference refuses at the step, refused here for every device (the kernel's bind also refuses them)
    chain.ordered('pd_nullspace', 'force_min', constants.get('force_min', -np.inf), 'force_max',
                  constants.get('force_max', np.inf))


def apply(m, d, state, *, bodies, device='reference', **optional):
    bodies = np.reshape(bodies, (-1,))
    jacp = pd_law.jacobian(m, d, bodies)[..., :3]
    jac = jacp.transpose(0, 1, 3, 2).reshape(d.nenv, 3 * bodies.size, m.nv)
    task_force, primary, secondary, submitted, _, valid = ops.run(
        'pd_nullspace', pd_law.inertia(m, d), jac, d.xpos[:, bodies].reshape(d.nenv, -1), d.qpos, d.qvel,
        state['target_xpos'], state['target_vel'], state['kp'], state['kd'], state['ref_qpos'], state['posture_kp'], state['posture_kd'],
        pd_law.timestep(m, d), device=device, **optional)
    return ({'qfrc_actuator': d.qfrc_actuator + submitted},
            {'task_force': task_force, 'valid': valid, 'primary': primary, 'secondary': secondary,
             'force': submitted})
