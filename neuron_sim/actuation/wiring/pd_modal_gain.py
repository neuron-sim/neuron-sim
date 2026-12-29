"""PD law ``pd_modal_gain``: implicit task PD with gains tuned per mode from frequency and damping ratio.

Constants ``bodies`` (the bodies whose origin positions form the task, three world axes each, in order)
and ``basis`` (task coordinates by modes; independent columns). Each step the law takes the world
Jacobians at the body origins and the inverse inertia ``mass_response`` of the implicit PD ports, gives
each mode the stiffness and damping of its target natural frequency and damping ratio at the mode's
effective inertia, solves all modes together, clips the joint force once and adds it to
``qfrc_actuator``. Optional constants ``force_min``, ``force_max`` (joint force bounds). Inputs
(``ImplicitPD(initial=...)`` and ``Solver.write``): ``pd_modal_gain_target_xpos``, ``_target_vel`` (per
task coordinate) and per mode ``_frequency_hz``, ``_damping_ratio`` and ``_enabled``. State
``pd_modal_gain_kp``, ``_kd`` (task matrices), ``_effective_inertia``, ``_modal_force``, ``_valid`` (per
mode), ``_unlimited_force`` and ``_force`` (its joint force).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('xpos', 'cdof', 'subtree_com')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('bodies', 'basis')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max')
INPUTS = ('target_xpos', 'target_vel', 'frequency_hz', 'damping_ratio', 'enabled')


def state(constants):
    ntask, nmode = np.shape(constants['basis'])
    return (('target_xpos', (ntask,), 'real'), ('target_vel', (ntask,), 'real'), ('frequency_hz', (nmode,), 'real'),
            ('damping_ratio', (nmode,), 'real'), ('enabled', (nmode,), 'bool'), ('kp', (ntask, ntask), 'real'),
            ('kd', (ntask, ntask), 'real'), ('effective_inertia', (nmode,), 'real'),
            ('modal_force', (nmode,), 'real'), ('valid', (nmode,), 'bool'), ('unlimited_force', ('nv',), 'real'),
            ('force', ('nv',), 'real'))


def check(model, constants):
    from neuron_sim.errors import OptionsError

    bodies = pd_law.check_body_list(model, 'pd_modal_gain', constants['bodies'])
    basis = np.asarray(constants['basis'])
    if basis.ndim != 2 or basis.shape[0] != 3 * bodies.size or not 0 < basis.shape[1] <= basis.shape[0]:
        raise OptionsError('actuation Options.pd_law: pd_law pd_modal_gain needs basis, (3 per body, modes) with at '
                           'most as '
                           'many modes as task coordinates')
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses it too,
    # with another message)
    chain.ordered('pd_modal_gain', 'force_min', constants.get('force_min', -np.inf), 'force_max',
                  constants.get('force_max', np.inf))


def apply(m, d, state, *, bodies, basis, device='reference', **optional):
    bodies = np.reshape(bodies, (-1,))
    jacp = pd_law.jacobian(m, d, bodies)[..., :3]
    jac = jacp.transpose(0, 2, 1, 3).reshape(d.nenv, m.nv, 3 * bodies.size)
    result = ops.run('pd_modal_gain',
        d.xpos[:, bodies].reshape(d.nenv, -1), jac, d.qvel, d.mass_response, state['target_xpos'],
        state['target_vel'], basis, state['frequency_hz'], state['damping_ratio'], pd_law.timestep(m, d),
        enabled=state['enabled'], device=device, **optional)
    return ({'qfrc_actuator': d.qfrc_actuator + result.qfrc_actuator},
            {'kp': result.kp, 'kd': result.kd, 'effective_inertia': result.effective_inertia,
             'modal_force': result.modal_force, 'valid': result.valid, 'unlimited_force': result.unlimited_force,
             'force': result.qfrc_actuator})
