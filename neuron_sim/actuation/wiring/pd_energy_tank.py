"""PD law ``pd_energy_tank``: transmission implicit PD whose positive work is paid from rechargeable tanks.

The law drives the actuators listed in ``group_slots`` toward actuator length and velocity targets,
solved with the joint inertia ``M`` and the held load (``qfrc_applied`` plus the joint loads of the
actuators it does not drive). Each group owns a tank: positive work is debited from it (drives that
would overdraw it are cut), braking recharges it by ``recovery_ratio`` up to its capacity. The driven
actuators get the law's force in place of their ordinary force; ``qfrc_actuator`` is recomputed through
the standard transmission with the model's tendon and joint force limits and gravity compensation
(``pd_law.replace_forces``). Constants ``group_slots`` (ngroup, k) actuator indices padded
with -1, ``capacity`` (joules, per group) and ``recovery_ratio`` (in [0, 1]). Inputs
(``ImplicitPD(initial=...)`` and ``Solver.write``): per actuator ``pd_energy_tank_target_length``,
``_target_velocity``, ``_kp``, ``_kd`` and ``_enabled`` (false: the actuator keeps its ordinary force).
An actuator in a group turned off by ``opt.disableactuator`` is never enabled: it gives zero force, as in
ordinary actuation, and draws nothing from its tank.
State per group ``pd_energy_tank_energy`` (the tank, carried from step to step; its initial value in
``ImplicitPD.initial`` is also what ``Solver.reset`` restores), ``_demand``, ``_scale``, ``_spent``,
``_braking``, ``_recovered``, ``_overflow``, ``_dissipated``; per actuator ``_unlimited_force``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('M', 'actuator_length', 'qfrc_applied')
WRITES = ('actuator_force', 'qfrc_actuator')
CONSTANTS = ('group_slots', 'capacity', 'recovery_ratio')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
INPUTS = ('target_length', 'target_velocity', 'kp', 'kd', 'enabled')
GROUP = ('energy', 'demand', 'scale', 'spent', 'braking', 'recovered', 'overflow', 'dissipated')


def state(constants):
    ngroup = int(np.shape(constants['group_slots'])[0])
    return (*((field, ('nu',), 'real') for field in INPUTS[:4]), ('enabled', ('nu',), 'bool'),
            *((field, (ngroup,), 'real') for field in GROUP), ('unlimited_force', ('nu',), 'real'))


def check(model, constants, nenv=None):
    pd_law.check_groups(model, 'pd_energy_tank', constants['group_slots'])
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses them too,
    # with other messages); a negative capacity leaves no energy in [0, capacity], which the reference refuses
    name = 'pd_energy_tank'
    slots = chain.group_slots(name, constants['group_slots'], model.nu)
    shape = (len(slots),)
    chain.constant(name, 'capacity', constants['capacity'], shape, nonnegative=True, env=nenv)
    ratio = chain.constant(name, 'recovery_ratio', constants['recovery_ratio'], shape, nonnegative=True, env=nenv)
    if np.any(ratio > 1):
        chain.refuse(name, f'constant recovery_ratio must lie in [0, 1], got {ratio[ratio > 1].flat[0]!r}')


def apply(m, d, state, *, group_slots, capacity, recovery_ratio, device='reference'):
    slots = pd_law.outputs(m)
    group_slots = np.asarray(group_slots)
    # actuators of disabled groups give no force, so the law does not count on them
    enabled = state['enabled'] & pd_law.switched_on(m)
    used = pd_law.grouped(m, group_slots, enabled)
    result = ops.run('pd_energy_tank',
        pd_law.inertia(m, d), d.actuator_moment[:, slots], d.actuator_length[:, slots], d.qvel,
        state['target_length'], state['target_velocity'], state['kp'], state['kd'], pd_law.timestep(m, d),
        group_slots, state['energy'], capacity, recovery_ratio, enabled=enabled,
        qfrc_applied=pd_law.actuator_load(m, d, used), device=device)
    return (pd_law.replace_forces(m, d, used, result.actuator_force),
            {**{field: getattr(result, field) for field in GROUP}, 'unlimited_force': result.unlimited_force})
