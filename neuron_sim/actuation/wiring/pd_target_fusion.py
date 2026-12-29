"""PD law ``pd_target_fusion``: implicit position PD of one body origin toward several weighted target estimates.

Constants ``body`` (the body whose origin is driven) and ``sources`` (the number of target estimates).
Each source contributes its confidence matrix times its own PD error; each step the law takes the body's
world Jacobian at its origin and the inverse inertia ``mass_response`` of the implicit PD ports, solves
the fused feedback implicitly, clips the joint force once and adds it to ``qfrc_actuator``. Optional
constants ``force_min``, ``force_max`` (joint force bounds). Inputs per source (``ImplicitPD(initial=...)``
and ``Solver.write``): ``pd_target_fusion_target_xpos``, ``_target_vel`` (world), ``_confidence`` (3, 3;
symmetric positive semidefinite, zero: ignored), ``_kp``, ``_kd`` and ``_enabled``. State
``pd_target_fusion_feedback``, ``_end_error`` (per source), ``_unlimited_force`` and ``_force`` (its joint
force). ``mass_response`` must be exactly symmetric.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('xpos', 'cdof', 'subtree_com')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('body', 'sources')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max')
INPUTS = ('target_xpos', 'target_vel', 'confidence', 'kp', 'kd', 'enabled')


def state(constants):
    count = int(constants['sources'])
    return (('target_xpos', (count, 3), 'real'), ('target_vel', (count, 3), 'real'),
            ('confidence', (count, 3, 3), 'real'), ('kp', (count,), 'real'), ('kd', (count,), 'real'),
            ('enabled', (count,), 'bool'), ('feedback', (count, 3), 'real'), ('end_error', (count, 3), 'real'),
            ('unlimited_force', ('nv',), 'real'), ('force', ('nv',), 'real'))


def check(model, constants, nenv=None):
    from neuron_sim.errors import OptionsError

    pd_law.check_body(model, 'pd_target_fusion', constants)
    sources = np.asarray(constants['sources'])
    if sources.ndim or sources.dtype.kind not in 'iu' or sources < 1:
        raise OptionsError('actuation Options.pd_law: pd_law pd_target_fusion needs sources, a positive number of '
                           'target estimates')
    # what the reference refuses at the step, refused here for every device (pd_target_fusion/reference.py:62,69)
    name = 'pd_target_fusion'
    low, high = (chain.constant(name, key, constants.get(key, default), (model.nv,), infinite=sign, env=nenv)
                 for key, default, sign in (('force_min', -np.inf, '-'), ('force_max', np.inf, '+')))
    chain.bracket(name, 'force_min', low, 'force_max', high, feasible=True)


def apply(m, d, state, *, body, sources, device='reference', **optional):
    result = ops.run('pd_target_fusion',
        d.xpos[:, body], pd_law.jacobian(m, d, [body])[:, 0, :, :3], d.qvel, d.mass_response, state['target_xpos'],
        state['target_vel'], state['kp'], state['kd'], pd_law.timestep(m, d), state['confidence'],
        enabled=state['enabled'], device=device, **optional)
    return ({'qfrc_actuator': d.qfrc_actuator + result.qfrc_actuator},
            {'feedback': result.feedback, 'end_error': result.end_error, 'unlimited_force': result.unlimited_force,
             'force': result.qfrc_actuator})
