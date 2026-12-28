"""Force-stage member ``drive_power_window``: drive energy over a sliding time window within a limit.

Constant ``group_slots`` (groups, slots) lists the actuators of each group (-1 pads); actuators it does
not list keep their force. The drive work of a group over the last ``window`` seconds may not exceed
``energy_limit`` (J): what is left, spread over this step, is the group's drive power budget, applied
like ``drive_power`` at the step's speed; regeneration is capped by ``regen_budget`` (W) and metered
separately. ``capacity`` (an integer) is the ring length, enough for all step intervals inside the
window. State ``drive_power_window_duration``, ``_drive`` and ``_regen`` (groups, capacity) and ``_cursor``
(groups) hold the ring and are fed back on the next step (zero: empty window); ``_available_energy``,
``_drive_energy`` and ``_regen_energy`` report the step.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.drives.drive_power_window.reference import WindowState
from neuron_sim.actuation.wiring.drive_dc_bus import listed
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('group_slots', 'capacity', 'window', 'energy_limit')
OPTIONAL = ('regen_budget', 'enabled')


def state(constants):
    groups = len(np.asarray(constants['group_slots']))
    ring = (groups, int(constants['capacity']))
    return (('duration', ring, 'real'), ('drive', ring, 'real'), ('regen', ring, 'real'),
            ('cursor', (groups,), 'int'), ('available_energy', (groups,), 'real'),
            ('drive_energy', (groups,), 'real'), ('regen_energy', (groups,), 'real'))


def check(model, constants):
    from neuron_sim.errors import OptionsError

    capacity = constants['capacity']
    if int(capacity) != capacity or int(capacity) < 1:
        raise OptionsError('actuation Options.inserts: drive_power_window needs capacity as a positive integer ring '
                           'length')


def apply(m, d, ctrl, force, state, *, group_slots, capacity, window, energy_limit, enabled=True, device='reference',
          **regen):
    candidate = force['actuator_force']
    slots = np.asarray(group_slots)
    ring = WindowState(state['duration'], state['drive'], state['regen'], state['cursor'])
    result = ops.run('drive_power_window', d.actuator_moment, d.qvel, candidate, slots, ring,
                     timestep(m, candidate.dtype), window, energy_limit, enabled=np.asarray(enabled, dtype=bool),
                     **regen, device=device)
    return ({'actuator_force': np.where(listed(slots, candidate.shape[1]), result.power.actuator_force, candidate)},
            {'duration': result.state.duration, 'drive': result.state.drive, 'regen': result.state.regen,
             'cursor': result.state.cursor, 'available_energy': result.available_energy,
             'drive_energy': result.drive_energy, 'regen_energy': result.regen_energy})
