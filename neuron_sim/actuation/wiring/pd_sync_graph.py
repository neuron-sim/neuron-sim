"""PD law ``pd_sync_graph``: implicit PD on the phase and rate of joint pairs, coupling them like gears.

Every joint is a hinge or a slide. Constants ``edges`` (pairs of degrees of freedom ``(a, b)``, one row
per edge) and ``ratio`` (nonzero, scalar or per edge). Each edge measures ``q[b] - ratio * q[a]`` and the
same difference of velocities; each step the law solves all edges together with the joint inertia ``M``
and the held load (``qfrc_applied`` plus the joint loads of ordinary actuation), clips the edge forces,
sums them onto both joints, applies the joint torque limit and adds the result to ``qfrc_actuator``.
Optional constants ``force_min``, ``force_max`` (edge force bounds) and ``torque_limit`` (symmetric joint
bound). Inputs per edge (``ImplicitPD(initial=...)`` and ``Solver.write``): ``pd_sync_graph_target_phase``,
``_target_velocity``, ``_kp``, ``_kd`` and ``_enabled`` (false: no force on that edge). State
``pd_sync_graph_unlimited_force``, ``_edge_force`` (per edge) and ``_force`` (its joint force).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law
from neuron_sim.actuation.wiring.implicit_pd_coupled import check_bounds

READS = ('M', 'qpos', 'qfrc_applied')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('edges', 'ratio')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max', 'torque_limit')
INPUTS = ('target_phase', 'target_velocity', 'kp', 'kd', 'enabled')


def state(constants):
    nedge = len(np.asarray(constants['edges']))
    return (*((field, (nedge,), 'real') for field in INPUTS[:4]), ('enabled', (nedge,), 'bool'),
            ('unlimited_force', (nedge,), 'real'), ('edge_force', (nedge,), 'real'), ('force', ('nv',), 'real'))


def check(model, constants, nenv=None):
    from neuron_sim.errors import OptionsError

    pd_law.joint_space(model, 'pd_sync_graph')
    edges = np.asarray(constants['edges'])
    if (edges.ndim != 2 or edges.shape[1] != 2 or not len(edges) or edges.dtype.kind not in 'iu'
            or np.any(edges < 0) or np.any(edges >= model.nv) or np.any(edges[:, 0] == edges[:, 1])):
        raise OptionsError('actuation Options.pd_law: pd_law pd_sync_graph needs edges, pairs of distinct degree of '
                           'freedom indices')
    # what the reference refuses at the step, refused here for every device (pd_sync_graph/reference.py:41-48 and
    # transmission_pd/reference.py:45-51: the edge force limits broadcast to (nenv, nedge); NaN force limits pass there)
    name = 'pd_sync_graph'
    ratio = chain.constant(name, 'ratio', constants['ratio'], (len(edges),), env=nenv)
    zero = ratio.astype(np.float32) == 0
    if np.any(zero):
        chain.refuse(name, f'constant ratio must be nonzero (also in float32), got {ratio[zero].flat[0]!r}')
    chain.constant(name, 'torque_limit', constants.get('torque_limit', np.inf), (model.nv,), nonnegative=True,
                   infinite='+', env=nenv)
    check_bounds(name, constants, (len(edges),), nenv)


def apply(m, d, state, *, edges, ratio, device='reference', **optional):
    result = ops.run('pd_sync_graph',
        pd_law.inertia(m, d), d.qpos, d.qvel, edges, ratio, state['target_phase'], state['target_velocity'],
        state['kp'], state['kd'], pd_law.timestep(m, d), enabled=state['enabled'], qfrc_applied=pd_law.held_load(d),
        device=device, **optional)
    return ({'qfrc_actuator': d.qfrc_actuator + result.qfrc_actuator},
            {'unlimited_force': result.unlimited_force, 'edge_force': result.edge_force,
             'force': result.qfrc_actuator})
