"""PD law ``pd_target_region``: implicit PD that pushes a body origin back into an ellipsoid when outside it.

Constant ``body``: the body whose origin is kept in the region. Each step the law finds the closest
point of the ellipsoid to the body origin; when the origin is outside, it takes the body's world
Jacobian at its origin and the inverse inertia ``mass_response`` of the implicit PD ports, solves the
inward feedback along the outward normal, clips the joint force once and adds it to ``qfrc_actuator``;
inside (and on the boundary) it adds nothing. Optional constants ``force_min``, ``force_max`` (joint force
bounds). Inputs (``ImplicitPD(initial=...)`` and ``Solver.write``): ``pd_target_region_center``,
``_rotation`` (3, 3; columns are the ellipsoid's orthonormal world axes), ``_semiaxes`` (positive; give
them before the first step), and per environment ``_kp`` and ``_kd``. State
``pd_target_region_closest``, ``_normal``, ``_distance``, ``_outside``, ``_feedback`` (inward magnitude,
negative when pushing) and ``_force`` (its joint force).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('xpos', 'cdof', 'subtree_com')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('body',)
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max')
INPUTS = ('center', 'rotation', 'semiaxes', 'kp', 'kd')


def state(constants):
    return (('center', (3,), 'real'), ('rotation', (3, 3), 'real'), ('semiaxes', (3,), 'real'), ('kp', (1,), 'real'),
            ('kd', (1,), 'real'), ('closest', (3,), 'real'), ('normal', (3,), 'real'), ('distance', (1,), 'real'),
            ('outside', (1,), 'bool'), ('feedback', (1,), 'real'), ('force', ('nv',), 'real'))


def check(model, constants, nenv=None):
    pd_law.check_body(model, 'pd_target_region', constants)
    # what the reference refuses at the step, refused here for every device (pd_target_region/reference.py:70,73)
    name = 'pd_target_region'
    low, high = (chain.constant(name, key, constants.get(key, default), (model.nv,), infinite='+-', env=nenv)
                 for key, default in (('force_min', -np.inf), ('force_max', np.inf)))
    chain.bracket(name, 'force_min', low, 'force_max', high)


def apply(m, d, state, *, body, device='reference', **optional):
    result = ops.run('pd_target_region',
        d.xpos[:, body], pd_law.jacobian(m, d, [body])[:, 0, :, :3], d.qvel, d.mass_response, state['center'],
        state['rotation'], state['semiaxes'], state['kp'][:, 0], state['kd'][:, 0], pd_law.timestep(m, d),
        device=device, **optional)
    return ({'qfrc_actuator': d.qfrc_actuator + result.qfrc_actuator},
            {'closest': result.closest, 'normal': result.normal, 'distance': result.distance,
             'outside': result.outside, 'feedback': result.feedback, 'force': result.qfrc_actuator})
