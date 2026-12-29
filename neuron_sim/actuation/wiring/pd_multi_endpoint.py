"""PD law ``pd_multi_endpoint``: weighted implicit pose PD of several body origins at once.

Constant ``bodies``: the bodies whose origin poses are driven, one six-axis task each (a body may be
listed twice). Each step the law takes their world Jacobians at the origins and the inverse inertia
``mass_response`` of the implicit PD ports, solves all tasks together, clips the summed joint force once
and adds it to ``qfrc_actuator``. Optional constants ``weight`` (per task, default one), ``force_min``,
``force_max`` (joint force bounds). Inputs per task (``ImplicitPD(initial=...)`` and ``Solver.write``):
``pd_multi_endpoint_target_xpos``, ``_target_xquat`` (a unit wxyz quaternion; give it before the first
step), ``_target_vel`` (world twist, linear then angular), ``_kp``, ``_kd`` (per world axis) and
``_enabled``. State ``pd_multi_endpoint_error``, ``_end_error``, ``_feedback``, ``_valid`` (per task axis),
``_unlimited_force`` and ``_force`` (its joint force). ``mass_response`` must be exactly symmetric.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('xpos', 'xquat', 'cdof', 'subtree_com')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('bodies',)
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('weight', 'force_min', 'force_max')
INPUTS = ('target_xpos', 'target_xquat', 'target_vel', 'kp', 'kd', 'enabled')


def state(constants):
    count = np.size(constants['bodies'])
    return (('target_xpos', (count, 3), 'real'), ('target_xquat', (count, 4), 'real'),
            *((field, (count, 6), 'real') for field in INPUTS[2:5]), ('enabled', (count,), 'bool'),
            *((field, (count, 6), 'real') for field in ('error', 'end_error', 'feedback')),
            ('valid', (count, 6), 'bool'), ('unlimited_force', ('nv',), 'real'), ('force', ('nv',), 'real'))


def check(model, constants):
    from neuron_sim.errors import OptionsError

    bodies = np.asarray(constants['bodies'])
    if (bodies.ndim != 1 or not bodies.size or bodies.dtype.kind not in 'iu'
            or np.any((bodies < 1) | (bodies >= model.nbody))):
        raise OptionsError('actuation Options.pd_law: pd_law pd_multi_endpoint needs body indices other than the world')
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses them too,
    # with other messages)
    name = 'pd_multi_endpoint'
    chain.values(name, 'weight', constants.get('weight', 1), nonnegative=True)
    chain.bracket(name, 'force_min', constants.get('force_min', -np.inf), 'force_max',
                  constants.get('force_max', np.inf), feasible=True)


def apply(m, d, state, *, bodies, device='reference', **optional):
    bodies = np.reshape(bodies, (-1,))
    result = ops.run('pd_multi_endpoint',
        d.xpos[:, bodies], d.xquat[:, bodies], pd_law.jacobian(m, d, bodies), d.qvel, d.mass_response,
        state['target_xpos'], state['target_xquat'], state['target_vel'], state['kp'], state['kd'],
        pd_law.timestep(m, d), enabled=state['enabled'], device=device, **optional)
    return ({'qfrc_actuator': d.qfrc_actuator + result.qfrc_actuator},
            {'error': result.error, 'end_error': result.end_error, 'feedback': result.feedback, 'valid': result.valid,
             'unlimited_force': result.unlimited_force, 'force': result.qfrc_actuator})
