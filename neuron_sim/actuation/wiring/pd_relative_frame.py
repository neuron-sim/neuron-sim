"""PD law ``pd_relative_frame``: implicit pose PD of one body relative to another moving body.

Constants ``body`` (the body whose origin pose is driven) and ``reference`` (the body whose origin frame
the target is given in). Each step the law takes both world Jacobians at the body origins, forms the
relative pose, twist and Jacobian in the reference body's axes, solves the six relative axes with the
inverse inertia ``mass_response`` of the implicit PD ports, and adds the joint force of the submitted
wrench to ``qfrc_actuator``; the reference body's degrees of freedom receive the reaction the relative
Jacobian gives them. Optional constants ``force_min``, ``force_max`` (joint force bounds, scalar or per
degree of freedom). Inputs (``ImplicitPD(initial=...)`` and ``Solver.write``):
``pd_relative_frame_target_xpos``, ``_target_xquat`` (a unit wxyz quaternion relative to the reference;
give it before the first step), ``_target_vel`` (relative twist in reference axes), ``_kp``, ``_kd`` and
``_enabled`` (per relative axis; false: no feedback). State ``pd_relative_frame_xpos``, ``_xquat``,
``_velocity`` (relative pose and twist at entry), ``_error``, ``_feedback``, ``_force`` (its joint force)
and ``_valid``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('xpos', 'xquat', 'cdof', 'subtree_com')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('body', 'reference')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max')
INPUTS = ('target_xpos', 'target_xquat', 'target_vel', 'kp', 'kd', 'enabled')


def state(constants):
    return (('target_xpos', (3,), 'real'), ('target_xquat', (4,), 'real'), ('target_vel', (6,), 'real'),
            ('kp', (6,), 'real'), ('kd', (6,), 'real'), ('enabled', (6,), 'bool'), ('xpos', (3,), 'real'),
            ('xquat', (4,), 'real'), ('velocity', (6,), 'real'), ('error', (6,), 'real'), ('feedback', (6,), 'real'),
            ('force', ('nv',), 'real'), ('valid', (6,), 'bool'))


def check(model, constants):
    pd_law.check_body(model, 'pd_relative_frame', constants, 'body', 'reference')
    # what the reference refuses at the step, refused here for every device (the kernel's bind also refuses them)
    chain.ordered('pd_relative_frame', 'force_min', constants.get('force_min', -np.inf), 'force_max',
                  constants.get('force_max', np.inf))


def apply(m, d, state, *, body, reference, device='reference', **optional):
    jac = pd_law.jacobian(m, d, [body, reference])
    result = ops.run('pd_relative_frame',
        d.xpos[:, body], d.xquat[:, body], jac[:, 0], d.xpos[:, reference], d.xquat[:, reference], jac[:, 1],
        d.qvel, d.mass_response, state['target_xpos'], state['target_xquat'], state['target_vel'], state['kp'],
        state['kd'], pd_law.timestep(m, d), enabled=state['enabled'], device=device, **optional)
    return ({'qfrc_actuator': d.qfrc_actuator + result.qfrc_actuator},
            {'xpos': result.xpos, 'xquat': result.xquat, 'velocity': result.velocity, 'error': result.error,
             'feedback': result.feedback, 'force': result.qfrc_actuator, 'valid': result.valid})
