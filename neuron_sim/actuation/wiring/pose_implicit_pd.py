"""PD law ``pose_implicit_pd``: world-frame six-axis implicit pose PD for one body.

Constant ``body``: the body whose origin pose is driven. Each step the law takes the body's world
Jacobian at its origin and the inverse inertia ``mass_response`` of the implicit PD ports, solves the
six task axes together, and adds the joint force of the submitted wrench to ``qfrc_actuator``.
Optional constants ``force_min``, ``force_max`` (joint force bounds, scalar or per degree of freedom).
Inputs (``ImplicitPD(initial=...)`` and ``Solver.write``): ``pose_implicit_pd_target_xpos``,
``_target_xquat`` (a unit wxyz quaternion; give it before the first step), ``_target_vel`` (world
twist, linear then angular), ``_kp``, ``_kd`` and ``_enabled`` (per task axis; false: no feedback).
State ``pose_implicit_pd_error``, ``_feedback``, ``_force`` (its joint force) and ``_valid``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('xpos', 'xquat', 'cdof', 'subtree_com')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('body',)
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max')
INPUTS = ('target_xpos', 'target_xquat', 'target_vel', 'kp', 'kd', 'enabled')


def state(constants):
    return (('target_xpos', (3,), 'real'), ('target_xquat', (4,), 'real'), ('target_vel', (6,), 'real'),
            ('kp', (6,), 'real'), ('kd', (6,), 'real'), ('enabled', (6,), 'bool'), ('error', (6,), 'real'),
            ('feedback', (6,), 'real'), ('force', ('nv',), 'real'), ('valid', (6,), 'bool'))


def check(model, constants):
    pd_law.check_body(model, 'pose_implicit_pd', constants)
    # what the reference refuses at the step, refused here for every device (pose_implicit_pd/reference.py:53-55; NaN
    # passes there, and the shape is left to the step)
    chain.ordered('pose_implicit_pd', 'force_min', constants.get('force_min', -np.inf), 'force_max',
                  constants.get('force_max', np.inf))


def apply(m, d, state, *, body, device='reference', **optional):
    result = ops.run('pose_implicit_pd',
        d.xpos[:, body], d.xquat[:, body], pd_law.jacobian(m, d, [body])[:, 0], d.qvel, d.mass_response,
        state['target_xpos'], state['target_xquat'], state['target_vel'], state['kp'], state['kd'],
        pd_law.timestep(m, d), enabled=state['enabled'], device=device, **optional)
    return ({'qfrc_actuator': d.qfrc_actuator + result.qfrc_actuator},
            {'error': result.error, 'feedback': result.feedback, 'force': result.qfrc_actuator,
             'valid': result.valid})
