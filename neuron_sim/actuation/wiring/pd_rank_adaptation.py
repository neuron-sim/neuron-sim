"""PD law ``pd_rank_adaptation``: rank-adaptive implicit task PD of body origins with the joint inertia.

Constants ``bodies`` (the bodies whose origin positions form the task, three world axes each, in order),
``cutoff``, ``damping_start`` and ``extra_damping``. Each step the law stacks the world Jacobians at the
body origins, keeps the task directions whose response through the joint inertia ``M`` lies above
``cutoff`` (adding damping as it nears it), drops the others, clips the joint force once and adds it to
``qfrc_actuator``. Ordinary actuation and ``qfrc_applied`` are not part of its solve. Optional constants
``force_min``, ``force_max`` (joint force bounds containing zero). Inputs (``ImplicitPD(initial=...)`` and
``Solver.write``): per task coordinate ``pd_rank_adaptation_target_xpos`` and ``_target_vel``, and per
environment ``_kp`` and ``_kd``. State ``pd_rank_adaptation_rank``, ``_spectrum`` and ``_valid`` (the kept
directions, descending), ``_projector`` (onto the kept task directions), ``_unreachable`` (the part of the
request in dropped directions), ``_end_error``, ``_feedback`` and ``_force`` (its submitted joint force).
The rank is stored as a 32-bit integer.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('M', 'xpos', 'cdof', 'subtree_com')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('bodies', 'cutoff', 'damping_start', 'extra_damping')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max')
INPUTS = ('target_xpos', 'target_vel', 'kp', 'kd')


def state(constants):
    ntask = 3 * np.size(constants['bodies'])

    def modes(model):
        return min(ntask, model.nv)

    return (('target_xpos', (ntask,), 'real'), ('target_vel', (ntask,), 'real'), ('kp', (1,), 'real'),
            ('kd', (1,), 'real'), ('rank', (1,), 'int'), ('spectrum', (modes,), 'real'), ('valid', (modes,), 'bool'),
            ('projector', (ntask, ntask), 'real'), ('unreachable', (ntask,), 'real'), ('end_error', (ntask,), 'real'),
            ('feedback', (ntask,), 'real'), ('force', ('nv',), 'real'))


def check(model, constants):
    pd_law.check_body_list(model, 'pd_rank_adaptation', constants['bodies'])
    # what the reference refuses at the step, refused here for every device (the kernel does not check them)
    # (a missing required constant is refused by the solver, which names it)
    name = 'pd_rank_adaptation'
    if 'cutoff' in constants and 'damping_start' in constants:
        cutoff = chain.values(name, 'cutoff', constants['cutoff'], positive=True)
        start = chain.values(name, 'damping_start', constants['damping_start'])
        chain.ordered(name, 'cutoff', cutoff, 'damping_start', start, strict=True)
    if 'extra_damping' in constants:
        chain.values(name, 'extra_damping', constants['extra_damping'], nonnegative=True)
    chain.bracket(name, 'force_min', constants.get('force_min', -np.inf), 'force_max', constants.get('force_max', np.inf),
                  zero=True)


def apply(m, d, state, *, bodies, cutoff, damping_start, extra_damping, device='reference', **optional):
    bodies = np.reshape(bodies, (-1,))
    jacp = pd_law.jacobian(m, d, bodies)[..., :3]
    jac = jacp.transpose(0, 1, 3, 2).reshape(d.nenv, 3 * bodies.size, m.nv)
    result = ops.run('pd_rank_adaptation',
        pd_law.inertia(m, d), jac, d.xpos[:, bodies].reshape(d.nenv, -1), d.qvel, state['target_xpos'],
        state['target_vel'], state['kp'][:, 0], state['kd'][:, 0], pd_law.timestep(m, d), cutoff=cutoff,
        damping_start=damping_start, extra_damping=extra_damping, device=device, **optional)
    return ({'qfrc_actuator': d.qfrc_actuator + result.qfrc_actuator},
            {'rank': result.rank, 'spectrum': result.spectrum, 'valid': result.valid, 'projector': result.projector,
             'unreachable': result.unreachable, 'end_error': result.end_error, 'feedback': result.feedback,
             'force': result.qfrc_actuator})
