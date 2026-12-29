"""PD law ``pd_path_follow``: implicit lateral PD pulling one body origin onto an open polyline.

Constants ``body`` (the body whose origin follows the path) and ``points`` (the number of path points, at
least two). Each step the law finds the closest point of the path (keeping to the previous segment and
arc length on ties), takes the body's world Jacobian at its origin and the inverse inertia
``mass_response`` of the implicit PD ports, pulls the origin onto the path across it, stops it at the two
outer ends, clips the joint force once and adds it to ``qfrc_actuator``. Optional constants
``force_min``, ``force_max`` (joint force bounds). Inputs (``ImplicitPD(initial=...)`` and
``Solver.write``): ``pd_path_follow_path`` (points, 3; world), and per environment ``_kp``, ``_kd`` and
``_enabled``. State carried from step to step: ``pd_path_follow_segment``, ``_arc`` and ``_started``
(false: no previous segment, as after ``Solver.reset``); further ``_valid``, ``_closest``, ``_tangent``,
``_lateral_error``, ``_endpoint`` (-1 at the start stop, +1 at the finish stop, 0 between),
``_unlimited_force`` and ``_force`` (its joint force). Segment and endpoint are stored as 32-bit integers.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('xpos', 'cdof', 'subtree_com')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('body', 'points')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max')
INPUTS = ('path', 'kp', 'kd', 'enabled')


def state(constants):
    return (('path', (int(constants['points']), 3), 'real'), ('kp', (1,), 'real'), ('kd', (1,), 'real'),
            ('enabled', (1,), 'bool'), ('segment', (1,), 'int'), ('arc', (1,), 'real'), ('started', (1,), 'bool'),
            ('valid', (1,), 'bool'), ('closest', (3,), 'real'), ('tangent', (3,), 'real'),
            ('lateral_error', (3,), 'real'), ('endpoint', (1,), 'int'), ('unlimited_force', ('nv',), 'real'),
            ('force', ('nv',), 'real'))


def check(model, constants):
    from neuron_sim.errors import OptionsError

    pd_law.check_body(model, 'pd_path_follow', constants)
    points = np.asarray(constants['points'])
    if points.ndim or points.dtype.kind not in 'iu' or points < 2:
        raise OptionsError('actuation Options.pd_law: pd_law pd_path_follow needs points, a number of path points of '
                           'at least two')
    # what the reference refuses at the step, refused here for every device (the kernel's bind also refuses them)
    chain.ordered('pd_path_follow', 'force_min', constants.get('force_min', -np.inf), 'force_max',
                  constants.get('force_max', np.inf))


def apply(m, d, state, *, body, points, device='reference', **optional):
    started = state['started'][:, 0]
    result = ops.run('pd_path_follow',
        d.xpos[:, body], state['path'], pd_law.jacobian(m, d, [body])[:, 0, :, :3], d.qvel, d.mass_response,
        state['kp'][:, 0], state['kd'][:, 0], pd_law.timestep(m, d),
        previous_segment=np.where(started, state['segment'][:, 0], -1),
        previous_arc=np.where(started, state['arc'][:, 0], 0), enabled=state['enabled'][:, 0],
        device=device, **optional)
    return ({'qfrc_actuator': d.qfrc_actuator + result.qfrc_actuator},
            {'segment': result.segment, 'arc': result.arc, 'started': np.ones_like(state['started']),
             'valid': result.valid, 'closest': result.closest, 'tangent': result.tangent,
             'lateral_error': result.lateral_error, 'endpoint': result.endpoint,
             'unlimited_force': result.unlimited_force, 'force': result.qfrc_actuator})
