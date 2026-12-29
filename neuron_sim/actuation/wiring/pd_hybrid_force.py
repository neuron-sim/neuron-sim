"""PD law ``pd_hybrid_force``: hybrid position and force control of body origins in task frames.

Constant ``bodies``: the bodies whose origins are controlled. Each body has a task frame (columns are
its local axes in world coordinates); on each local axis it either tracks a position, prescribes a force,
or is free. Each step the law takes the world Jacobians at the body origins and the inverse inertia
``mass_response`` of the implicit PD ports, solves the tracked axes implicitly with the prescribed
forces applied, clips the joint force once, and adds it to ``qfrc_actuator``. Optional constants
``force_min``, ``force_max`` (joint force bounds). Inputs per body (``ImplicitPD(initial=...)`` and
``Solver.write``): ``pd_hybrid_force_frame`` (3, 3; a proper rotation, give it before the first step),
``_target_xpos`` (world), ``_target_vel``, ``_target_force``, ``_position_mask``, ``_force_mask``,
``_kp``, ``_kd`` (local, per axis) and ``_enabled``. State ``pd_hybrid_force_task_force``, ``_valid``
(per axis), ``_unlimited_force`` and ``_force`` (its joint force).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('xpos', 'cdof', 'subtree_com')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('bodies',)
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max')
INPUTS = ('frame', 'target_xpos', 'target_vel', 'target_force', 'position_mask', 'force_mask', 'kp', 'kd',
          'enabled')


def state(constants):
    count = np.size(constants['bodies'])
    axes = (count, 3)
    return (('frame', (count, 3, 3), 'real'), *((field, axes, 'real') for field in INPUTS[1:4]),
            ('position_mask', axes, 'bool'), ('force_mask', axes, 'bool'), ('kp', axes, 'real'),
            ('kd', axes, 'real'), ('enabled', (count,), 'bool'), ('task_force', axes, 'real'),
            ('valid', axes, 'bool'), ('unlimited_force', ('nv',), 'real'), ('force', ('nv',), 'real'))


def check(model, constants):
    pd_law.check_body_list(model, 'pd_hybrid_force', constants['bodies'])
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses it too,
    # with another message)
    chain.bracket('pd_hybrid_force', 'force_min', constants.get('force_min', -np.inf), 'force_max',
                  constants.get('force_max', np.inf), feasible=True)


def apply(m, d, state, *, bodies, device='reference', **optional):
    bodies = np.reshape(bodies, (-1,))
    result = ops.run('pd_hybrid_force',
        d.xpos[:, bodies], pd_law.jacobian(m, d, bodies)[..., :3], d.qvel, d.mass_response, state['frame'],
        state['target_xpos'], state['target_vel'], state['target_force'], state['position_mask'],
        state['force_mask'], state['kp'], state['kd'], pd_law.timestep(m, d), enabled=state['enabled'],
        device=device, **optional)
    return ({'qfrc_actuator': d.qfrc_actuator + result.qfrc_actuator},
            {'task_force': result.task_force, 'valid': result.valid, 'unlimited_force': result.unlimited_force,
             'force': result.qfrc_actuator})
