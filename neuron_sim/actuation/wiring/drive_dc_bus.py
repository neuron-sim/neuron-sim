"""Force-stage member ``drive_dc_bus``: DC supplies with series resistance and storage rationing drive power.

Constant ``group_slots`` (groups, slots) lists the actuators of each supply (-1 pads); actuators it does
not list keep their force. Each supply (``open_voltage``, ``resistance``, storage ``capacity`` in joules)
meets the electrical power of its drives at the step's speed (``drive_efficiency``, ``regen_efficiency``)
within ``drive_budget`` and ``regen_budget``; only the excess direction is rationed and the rationed
forces replace the law forces. State ``drive_dc_bus_drawn`` (per supply, ``capacity`` minus the stored
energy; zero: full storage) is fed back on the next step; ``_bus_power``, ``_bus_voltage``, ``_current``
and ``_loss`` report the step.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import parameters, timestep

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('group_slots', 'capacity', 'open_voltage', 'resistance', 'drive_budget', 'regen_budget')
OPTIONAL = ('drive_efficiency', 'regen_efficiency', 'enabled')


def listed(group_slots, nu):
    """Mask of the actuators that ``group_slots`` lists."""
    slots = np.asarray(group_slots)
    mask = np.zeros(nu, dtype=bool)
    mask[slots[slots >= 0]] = True
    return mask


def state(constants):
    groups = len(np.asarray(constants['group_slots']))
    return (('drawn', (groups,), 'real'), ('bus_power', (groups,), 'real'), ('bus_voltage', (groups,), 'real'),
            ('current', (groups,), 'real'), ('loss', (groups,), 'real'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, before its state is sized:
    ``group_slots`` as ``chain.group_slots``; ``capacity`` finite and nonnegative, scalar or per group (no
    environment axis); ``open_voltage`` positive and ``resistance``, ``drive_budget``, ``regen_budget`` finite and
    nonnegative, per group or per environment; ``drive_efficiency`` and ``regen_efficiency`` in (0, 1]."""
    name = 'drive_dc_bus'
    groups = (len(chain.group_slots(name, constants['group_slots'], model.nu)),)
    chain.constant(name, 'capacity', constants['capacity'], groups, nonnegative=True, env=False)
    chain.constant(name, 'open_voltage', constants['open_voltage'], groups, positive=True, env=nenv)
    for key in ('resistance', 'drive_budget', 'regen_budget'):
        chain.constant(name, key, constants[key], groups, nonnegative=True, env=nenv)
    for key in ('drive_efficiency', 'regen_efficiency'):
        chain.fraction(name, key, constants.get(key, 1.), (model.nu,), env=nenv)
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses it too):
    # an enabled mask that does not broadcast to (nenv, nu)
    chain.constant(name, 'enabled', np.asarray(constants.get('enabled', True), dtype=bool), (model.nu,), env=nenv)


def apply(m, d, ctrl, force, state, *, group_slots, capacity, enabled=True, device='reference', **constants):
    candidate = force['actuator_force']
    dtype = candidate.dtype
    slots = np.asarray(group_slots)
    (capacity,) = parameters(dtype, (len(slots),), capacity)
    result = ops.run('drive_dc_bus', d.actuator_moment, d.qvel, candidate, slots, capacity - state['drawn'], capacity,
                     timestep(m, dtype), enabled=np.asarray(enabled, dtype=bool), **constants, device=device)
    return ({'actuator_force': np.where(listed(slots, candidate.shape[1]), result.actuator_force, candidate)},
            {'drawn': capacity - result.energy, 'bus_power': result.bus_power, 'bus_voltage': result.bus_voltage,
             'current': result.current, 'loss': result.loss})
