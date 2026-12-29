"""PD law ``implicit_pd_energy_budget``: transmission implicit PD rationed by stored energy per group.

The law drives the actuators listed in ``group_slots`` toward actuator length and velocity targets,
solved with the joint inertia ``M`` and the held load (``qfrc_applied`` plus the joint loads of the
actuators it does not drive). Positive work predicted for the step is scaled down to the energy each
group holds; braking work recharges the group up to its capacity and regeneration limit. The driven
actuators get the law's force in place of their ordinary force; ``qfrc_actuator`` is recomputed through
the standard transmission with the model's tendon and joint force limits and gravity compensation
(``pd_law.replace_forces``). Constants ``group_slots`` (ngroup, k) actuator indices padded
with -1, ``capacity`` (joules, per group); optional ``regen_limit`` (joules per step). Inputs
(``ImplicitPD(initial=...)`` and ``Solver.write``): per actuator ``implicit_pd_energy_budget_target_length``,
``_target_velocity``, ``_kp``, ``_kd`` and ``_enabled`` (false: the actuator keeps its ordinary force).
An actuator in a group turned off by ``opt.disableactuator`` is never enabled: it gives zero force, as in
ordinary actuation, and spends no energy.
State per group ``implicit_pd_energy_budget_energy`` (carried from step to step, initial value in
``ImplicitPD.initial``, within [0, capacity]), ``_demand``, ``_scale``, ``_spent``, ``_recovered``,
``_dissipated``; per actuator ``_unlimited_force``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('M', 'actuator_length', 'qfrc_applied')
WRITES = ('actuator_force', 'qfrc_actuator')
CONSTANTS = ('group_slots', 'capacity')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('regen_limit',)
INPUTS = ('target_length', 'target_velocity', 'kp', 'kd', 'enabled')
GROUP = ('energy', 'demand', 'scale', 'spent', 'recovered', 'dissipated')


def state(constants):
    ngroup = int(np.shape(constants['group_slots'])[0])
    return (*((field, ('nu',), 'real') for field in INPUTS[:4]), ('enabled', ('nu',), 'bool'),
            *((field, (ngroup,), 'real') for field in GROUP), ('unlimited_force', ('nu',), 'real'))


def check(model, constants, nenv=None):
    """Refuse constants the law cannot run with when the step is declared: ``group_slots`` actuator indices
    padded with -1, each actuator at most once; ``capacity`` and ``regen_limit`` nonnegative (+inf allowed: the
    energy must lie in [0, capacity]), scalar, per group or per environment."""
    name = 'implicit_pd_energy_budget'
    pd_law.check_groups(model, name, constants['group_slots'])
    # what the reference and the kernel's bind refuse at the step, refused here for every device (one message)
    groups = (len(chain.group_slots(name, constants['group_slots'], model.nu)),)
    for key, value in (('capacity', constants['capacity']), ('regen_limit', constants.get('regen_limit', 0))):
        chain.constant(name, key, value, groups, nonnegative=True, infinite='+', env=nenv)


def apply(m, d, state, *, group_slots, capacity, regen_limit=0, device='reference'):
    slots = pd_law.outputs(m)
    group_slots = np.asarray(group_slots)
    # actuators of disabled groups give no force, so the law does not count on them
    enabled = state['enabled'] & pd_law.switched_on(m)
    used = pd_law.grouped(m, group_slots, enabled)
    result = ops.run('implicit_pd_energy_budget',
        pd_law.inertia(m, d), d.actuator_moment[:, slots], d.actuator_length[:, slots], d.qvel,
        state['target_length'], state['target_velocity'], state['kp'], state['kd'], pd_law.timestep(m, d),
        group_slots, state['energy'], capacity, regen_limit, enabled,
        pd_law.actuator_load(m, d, used), device=device)
    return (pd_law.replace_forces(m, d, used, result.actuator_force),
            {'energy': result.energy, 'demand': result.demand, 'scale': result.scale, 'spent': result.spent,
             'recovered': result.recovered, 'dissipated': result.dissipated,
             'unlimited_force': result.unlimited_force})
