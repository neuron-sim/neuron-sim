"""Force-stage member ``drive_visco_link``: a generalized Maxwell viscoelastic link between drive and actuator.

The drive side moves with ``drive_visco_link_drive_position`` and ``drive_visco_link_drive_velocity``
(actuator coordinate; ``Options(initial=...)`` and ``Solver.write``), the load side is ``actuator_length``
and ``actuator_velocity``. An equilibrium spring ``stiffness`` (nu,) acts in parallel with Maxwell
branches ``branch_stiffness`` (nu, nbranch) of ``relaxation_time``; optional ``enabled`` (bool, broadcast to
(nu, nbranch)) freezes branches where false. The force on the load replaces the actuator force. State
``branch_strain`` (nu, nbranch) (fed back on the next step; zero, the default, is relaxed branches;
starting values with ``Options(initial=...)``), ``stored_energy`` and ``dissipated_energy`` (joules this
step).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.implicit_pd_coupled import shaped
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ()
CONSTANTS = ('stiffness', 'branch_stiffness', 'relaxation_time')
OPTIONAL = ('enabled',)
INPUTS = ('drive_position', 'drive_velocity')


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared: ``branch_stiffness`` (nu, nbranch)
    and ``stiffness`` (scalar or per actuator) finite and nonnegative; ``relaxation_time`` broadcasting to
    (nu, nbranch), finite and positive on the active branches (enabled, positive stiffness); boolean ``enabled``
    broadcasting to (nenv, nu, nbranch)."""
    from neuron_sim.errors import OptionsError

    shape = np.shape(constants['branch_stiffness'])
    if len(shape) != 2 or shape[0] != model.nu:
        raise OptionsError('actuation Options.inserts: drive_visco_link needs branch_stiffness of shape (nu, nbranch)')
    # what the reference and the kernel's bind refuse at the step, refused here for every device (one message)
    name = 'drive_visco_link'
    chain.constant(name, 'stiffness', constants['stiffness'], (model.nu,), nonnegative=True, env=False)
    branch = chain.constant(name, 'branch_stiffness', constants['branch_stiffness'], shape, nonnegative=True,
                            env=False)
    enabled = chain.boolean(name, 'enabled', constants.get('enabled', True))
    chain.constant(name, 'enabled', enabled, shape, env=nenv)
    times = np.broadcast_to(shaped(name, 'relaxation_time', constants['relaxation_time'], shape, False), shape)
    active = enabled & (branch > 0)
    chain.values(name, 'relaxation_time', np.where(active, times, 1), positive=True)


def state(constants):
    branches = np.shape(constants['branch_stiffness'])[1]
    return (('drive_position', ('nu',), 'real'), ('drive_velocity', ('nu',), 'real'),
            ('branch_strain', ('nu', branches), 'real'), ('stored_energy', ('nu',), 'real'),
            ('dissipated_energy', ('nu',), 'real'))


def apply(m, d, ctrl, force, state, *, stiffness, branch_stiffness, relaxation_time, enabled=True, device='reference'):
    dtype = force['actuator_force'].dtype
    result = ops.run(
        'drive_visco_link', state['drive_position'], d.actuator_length.astype(dtype, copy=False),
        state['drive_velocity'], d.actuator_velocity.astype(dtype, copy=False), stiffness,
        np.asarray(branch_stiffness, dtype=dtype), relaxation_time, timestep(m, dtype), state['branch_strain'],
        enabled=np.asarray(enabled), device=device)
    return ({'actuator_force': result.load_force},
            {'branch_strain': result.branch_strain, 'stored_energy': result.stored_energy,
             'dissipated_energy': result.dissipated_energy})
