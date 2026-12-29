"""PD law ``pd_inverse_feedforward``: implicit joint PD with inverse-dynamics feedforward.

Every joint is a hinge or a slide. The law adds the feedforward ``M @ target_qacc + qfrc_bias`` to the
joint PD request, solves with the joint inertia ``M`` and the held load (``qfrc_applied`` plus the joint
loads of ordinary actuation, minus ``qfrc_bias``), clips once and adds its force to ``qfrc_actuator``.
Optional constants ``force_min``, ``force_max``, ``passive`` (per degree of freedom: no drive) and
``feedforward`` (false: PD only). Inputs per degree of freedom (``ImplicitPD(initial=...)`` and
``Solver.write``): ``pd_inverse_feedforward_target_qpos``, ``_target_qvel``, ``_target_qacc``, ``_kp``,
``_kd`` and ``_enabled`` (false: no force). State ``pd_inverse_feedforward_feedforward_force``,
``_unlimited_force`` and ``_force``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('M', 'qpos', 'qfrc_applied', 'qfrc_bias')
WRITES = ('qfrc_actuator',)
CONSTANTS = ()
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max', 'passive', 'feedforward')
INPUTS = ('target_qpos', 'target_qvel', 'target_qacc', 'kp', 'kd', 'enabled')


def state(constants):
    return (*((field, ('nv',), 'real') for field in INPUTS[:5]), ('enabled', ('nv',), 'bool'),
            ('feedforward_force', ('nv',), 'real'), ('unlimited_force', ('nv',), 'real'), ('force', ('nv',), 'real'))


def check(model, constants):
    pd_law.joint_space(model, 'pd_inverse_feedforward')
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses it too,
    # with another message)
    chain.ordered('pd_inverse_feedforward', 'force_min', constants.get('force_min', -np.inf), 'force_max',
                  constants.get('force_max', np.inf))


def apply(m, d, state, *, device='reference', **optional):
    feedforward_force, unlimited, force, *_ = ops.run('pd_inverse_feedforward',
        pd_law.inertia(m, d), d.qfrc_bias, d.qpos, d.qvel, state['target_qpos'], state['target_qvel'],
        state['target_qacc'], state['kp'], state['kd'], pd_law.timestep(m, d), enabled=state['enabled'],
        qfrc_applied=pd_law.held_load(d), device=device, **optional)
    return ({'qfrc_actuator': d.qfrc_actuator + force},
            {'feedforward_force': feedforward_force, 'unlimited_force': unlimited, 'force': force})
