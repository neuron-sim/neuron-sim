"""PD law ``pd_moving_reference``: implicit pose PD of one body toward a target given in a moving frame.

Constant ``body``: the body whose origin pose is driven. The target pose and twist are given relative to
a prescribed reference frame whose world pose and twist are inputs; each step the law carries the
target into world coordinates, takes the body's world Jacobian at its origin and the inverse inertia
``mass_response`` of the implicit PD ports, solves the six world axes together, and adds the joint
force of the submitted wrench to ``qfrc_actuator``. The reference frame receives no reaction. Optional
constants ``force_min``, ``force_max`` (joint force bounds, scalar or per degree of freedom). Inputs
(``ImplicitPD(initial=...)`` and ``Solver.write``): ``pd_moving_reference_ref_xpos``, ``_ref_xquat`` (a
unit wxyz quaternion; give it before the first step), ``_ref_vel`` (world twist at the reference origin,
linear then angular), ``_target_xpos``, ``_target_xquat`` (unit, relative to the reference),
``_target_vel`` (relative twist in reference axes), ``_kp``, ``_kd`` and ``_enabled`` (per world axis;
false: no feedback). State ``pd_moving_reference_world_xpos``, ``_world_xquat``, ``_world_vel`` (the
target in world coordinates), ``_error``, ``_feedback``, ``_force`` (its joint force) and ``_valid``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('xpos', 'xquat', 'cdof', 'subtree_com')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('body',)
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max')
INPUTS = ('ref_xpos', 'ref_xquat', 'ref_vel', 'target_xpos', 'target_xquat', 'target_vel', 'kp', 'kd', 'enabled')


def state(constants):
    return (('ref_xpos', (3,), 'real'), ('ref_xquat', (4,), 'real'), ('ref_vel', (6,), 'real'),
            ('target_xpos', (3,), 'real'), ('target_xquat', (4,), 'real'), ('target_vel', (6,), 'real'),
            ('kp', (6,), 'real'), ('kd', (6,), 'real'), ('enabled', (6,), 'bool'), ('world_xpos', (3,), 'real'),
            ('world_xquat', (4,), 'real'), ('world_vel', (6,), 'real'), ('error', (6,), 'real'),
            ('feedback', (6,), 'real'), ('force', ('nv',), 'real'), ('valid', (6,), 'bool'))


def check(model, constants):
    pd_law.check_body(model, 'pd_moving_reference', constants)
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses it too,
    # with another message)
    chain.ordered('pd_moving_reference', 'force_min', constants.get('force_min', -np.inf), 'force_max',
                  constants.get('force_max', np.inf))


def apply(m, d, state, *, body, device='reference', **optional):
    result = ops.run('pd_moving_reference',
        d.xpos[:, body], d.xquat[:, body], pd_law.jacobian(m, d, [body])[:, 0], state['ref_xpos'],
        state['ref_xquat'], state['ref_vel'], d.qvel, d.mass_response, state['target_xpos'], state['target_xquat'],
        state['target_vel'], state['kp'], state['kd'], pd_law.timestep(m, d), enabled=state['enabled'],
        device=device, **optional)
    return ({'qfrc_actuator': d.qfrc_actuator + result.qfrc_actuator},
            {'world_xpos': result.target_xpos, 'world_xquat': result.target_xquat, 'world_vel': result.target_vel,
             'error': result.error, 'feedback': result.feedback, 'force': result.qfrc_actuator,
             'valid': result.valid})
