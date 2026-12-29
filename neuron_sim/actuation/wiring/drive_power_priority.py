"""Force-stage member ``drive_power_priority``: priority tiers share each group's electrical power budget.

Actuators that ``group_slots`` does not list keep their force. State ``drive_power_priority_allocated_power``
and ``_unmet_power`` per actuator and ``_group_used`` per group, all of the last step.
"""

import numpy as np

from neuron_sim.actuation.wiring import chain

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('group_slots', 'drive_budget', 'minimum_power', 'priority')
OPTIONAL = ('weight', 'power_limit', 'drive_efficiency', 'enabled')


def state(constants):
    groups = len(np.asarray(constants['group_slots']))
    return (('allocated_power', ('nu',), 'real'), ('unmet_power', ('nu',), 'real'),
            ('group_used', (groups,), 'real'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, before its state is sized:
    ``group_slots`` as ``chain.group_slots``; ``drive_budget`` (per group) and ``minimum_power`` finite and
    nonnegative; ``weight`` positive; ``power_limit`` nonnegative (+inf allowed); ``drive_efficiency`` in
    (0, 1]; integer ``priority``; boolean ``enabled``. Each may carry one environment axis of ``nenv`` rows."""
    name, shape = 'drive_power_priority', (model.nu,)
    groups = (len(chain.group_slots(name, constants['group_slots'], model.nu)),)
    chain.constant(name, 'drive_budget', constants['drive_budget'], groups, nonnegative=True, env=nenv)
    chain.constant(name, 'minimum_power', constants['minimum_power'], shape, nonnegative=True, env=nenv)
    chain.constant(name, 'weight', constants.get('weight', 1.), shape, positive=True, env=nenv)
    chain.constant(name, 'power_limit', constants.get('power_limit', np.inf), shape, nonnegative=True,
                   infinite='+', env=nenv)
    chain.fraction(name, 'drive_efficiency', constants.get('drive_efficiency', 1.), shape, env=nenv)
    chain.integer(name, 'priority', constants['priority'], shape, env=nenv)
    # what the reference and the kernel's bind refuse at the step, refused here for every device (one message)
    chain.constant(name, 'enabled', chain.boolean(name, 'enabled', constants.get('enabled', True)), shape, env=nenv)


def apply(m, d, ctrl, force, state, *, group_slots, drive_budget, minimum_power, priority, device='reference',
          **optional):
    candidate = force['actuator_force']
    slots = np.asarray(group_slots)
    result = chain.run('drive_power_priority', d.actuator_moment, d.qvel, candidate, slots, drive_budget,
                       minimum_power, np.asarray(priority), device=device, **optional)
    listed = np.zeros(candidate.shape[1], dtype=bool)
    listed[slots[slots >= 0]] = True
    return ({'actuator_force': np.where(listed, result.actuator_force, candidate)},
            {'allocated_power': result.allocated_power, 'unmet_power': result.unmet_power,
             'group_used': result.group_used})
