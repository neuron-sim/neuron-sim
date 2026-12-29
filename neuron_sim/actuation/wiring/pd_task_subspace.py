"""PD law ``pd_task_subspace``: implicit pose PD of one body on a selectable subset of task-frame axes.

Constant ``body``: the body whose origin pose is driven. Each step the law takes the body's world
Jacobian at its origin and the inverse inertia ``mass_response`` of the implicit PD ports, expresses the
pose error, the target twist and the Jacobian in the task frame, keeps only the selected axes, solves
them together, clips the task force once and adds its joint force to ``qfrc_actuator``. Optional
constants ``force_min``, ``force_max`` (task force bounds, scalar or per task axis). Inputs
(``ImplicitPD(initial=...)`` and ``Solver.write``): ``pd_task_subspace_target_xpos``, ``_target_xquat``
(a unit wxyz quaternion), ``_target_vel`` (world twist, linear then angular), ``_task_xquat`` (unit wxyz,
task frame to world; give both quaternions before the first step), ``_active``, ``_kp`` and ``_kd`` (per
task axis, linear then angular; false: the axis is free). State ``pd_task_subspace_error`` and
``_velocity_error`` (in the task frame), ``_feedback`` and ``_task_force`` (before and after the clip),
``_force`` (its joint force) and ``_valid``.
"""

from neuron_sim import ops
from neuron_sim.actuation.wiring import pd_law
from neuron_sim.actuation.wiring.implicit_pd_coupled import check_bounds

READS = ('xpos', 'xquat', 'cdof', 'subtree_com')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('body',)
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max')
INPUTS = ('target_xpos', 'target_xquat', 'target_vel', 'task_xquat', 'active', 'kp', 'kd')


def state(constants):
    return (('target_xpos', (3,), 'real'), ('target_xquat', (4,), 'real'), ('target_vel', (6,), 'real'),
            ('task_xquat', (4,), 'real'), ('active', (6,), 'bool'), ('kp', (6,), 'real'), ('kd', (6,), 'real'),
            ('error', (6,), 'real'), ('velocity_error', (6,), 'real'), ('feedback', (6,), 'real'),
            ('task_force', (6,), 'real'), ('force', ('nv',), 'real'), ('valid', (6,), 'bool'))


def check(model, constants, nenv=None):
    pd_law.check_body(model, 'pd_task_subspace', constants)
    # what the reference refuses at the step, refused here for every device (pd_task_subspace/reference.py:47-66: the
    # force limits broadcast to (nenv, 6) task axes; task_position_pd/reference.py:45; NaN passes there)
    check_bounds('pd_task_subspace', constants, (6,), nenv)


def apply(m, d, state, *, body, device='reference', **optional):
    result = ops.run('pd_task_subspace',
        d.xpos[:, body], d.xquat[:, body], pd_law.jacobian(m, d, [body])[:, 0], d.qvel, d.mass_response,
        state['target_xpos'], state['target_xquat'], state['target_vel'], state['task_xquat'], state['active'],
        state['kp'], state['kd'], pd_law.timestep(m, d), device=device, **optional)
    return ({'qfrc_actuator': d.qfrc_actuator + result.qfrc_actuator},
            {'error': result.error, 'velocity_error': result.velocity_error, 'feedback': result.feedback,
             'task_force': result.task_force, 'force': result.qfrc_actuator, 'valid': result.valid})
