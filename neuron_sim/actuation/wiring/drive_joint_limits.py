"""Force-stage member ``drive_joint_limits``: force slew limits and shared bidirectional power budgets.

The law force is the request. Constant ``group_slots`` (groups, slots) partitions every actuator into
power groups (-1 pads). From the force of the previous step, each actuator may change by at most ``rise``
upward and ``fall`` downward per second; within that window each group's driving and regenerating power
at the step's speed stay within ``drive_budget`` and ``regen_budget``, and the feasible force nearest to
the request replaces the law force. A group that cannot fund the least force its slew window allows
stops the step with ValueError. State ``drive_joint_limits_previous`` (the force of the last step; zero
at the start, or give it with ``Options(initial=...)``) is fed back on the next step; ``_drive_used`` and
``_regen_used`` (per group) report the step.
"""

import numpy as np

from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('rise', 'fall', 'group_slots', 'drive_budget', 'regen_budget')


def state(constants):
    groups = len(np.asarray(constants['group_slots']))
    return (('previous', ('nu',), 'real'), ('drive_used', (groups,), 'real'), ('regen_used', (groups,), 'real'))


def check(model, constants, nenv=None):
    from neuron_sim.errors import OptionsError

    slots = np.asarray(constants['group_slots'])
    if (slots.ndim != 2 or slots.dtype.kind not in 'iu' or np.any(slots < -1)
            or not np.array_equal(np.sort(slots[slots >= 0]), np.arange(model.nu))):
        raise OptionsError('actuation Options.inserts: drive_joint_limits needs group_slots that list every actuator '
                           'once, -1 pads')
    # what the reference refuses at the step, refused here for every device (the kernel's bind too, with another
    # message): finite and nonnegative, rise and fall broadcasting to (nenv, nu), the budgets to (nenv, groups)
    for key, shape in (('rise', (model.nu,)), ('fall', (model.nu,)), ('drive_budget', (len(slots),)),
                       ('regen_budget', (len(slots),))):
        chain.constant('drive_joint_limits', key, constants[key], shape, nonnegative=True, env=nenv)


def apply(m, d, ctrl, force, state, *, rise, fall, group_slots, drive_budget, regen_budget, device='reference'):
    candidate = force['actuator_force']
    result = chain.run(
        'drive_joint_limits', d.actuator_moment, d.qvel, state['previous'], candidate, timestep(m, candidate.dtype),
        rise, fall, np.asarray(group_slots), drive_budget, regen_budget, device=device)
    return ({'actuator_force': result.actuator_force},
            {'previous': result.history, 'drive_used': result.drive_used, 'regen_used': result.regen_used})
