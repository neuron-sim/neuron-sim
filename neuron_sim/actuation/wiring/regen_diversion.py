"""Force-stage member ``regen_diversion``: shared regenerative braking into storage and a dump load.

Constant ``group_slots`` (groups, slots) lists the actuators of each bus (-1 pads); actuators it does not
list keep their force. At the step's speed, braking power of listed actuators first offsets the driving
power of the bus, then charges storage (``capacity`` in joules, within ``charge_limit`` watts), then heats
the dump load (within ``dump_limit`` watts, faded from ``onset`` to ``cutoff`` by its temperature); braking
forces are scaled down only when some surplus is rejected, and the scaled forces replace the law forces.
State ``regen_diversion_energy`` (per bus; zero: empty) and ``_temperature`` (per bus, raw degrees Celsius
of the dump load: give the starting temperature, normally ``ambient``, with ``Options(initial=...)``) are
fed back on the next step, the dump cooling through ``heat_capacity`` and ``conductance``;
``_unmet_force``, ``_shared_power``, ``_supply_power``, ``_charge_power`` and ``_dump_power`` report the step.
"""

import numpy as np

from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.drive_dc_bus import listed
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('group_slots', 'capacity', 'charge_limit', 'dump_limit', 'ambient', 'heat_capacity', 'conductance',
             'onset', 'cutoff')


def state(constants):
    groups = len(np.asarray(constants['group_slots']))
    return (('energy', (groups,), 'real'), ('temperature', (groups,), 'real'), ('unmet_force', ('nu',), 'real'),
            ('shared_power', (groups,), 'real'), ('supply_power', (groups,), 'real'),
            ('charge_power', (groups,), 'real'), ('dump_power', (groups,), 'real'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, before its state is sized:
    ``group_slots`` as ``chain.group_slots``; every other constant finite, scalar, per group or per environment;
    ``capacity``, ``charge_limit``, ``dump_limit`` and ``conductance`` nonnegative, ``heat_capacity`` positive,
    ``onset`` below ``cutoff``."""
    name = 'regen_diversion'
    groups = (len(chain.group_slots(name, constants['group_slots'], model.nu)),)
    values = {key: chain.constant(name, key, constants[key], groups, positive=key == 'heat_capacity',
                                  nonnegative=key in ('capacity', 'charge_limit', 'dump_limit', 'conductance'),
                                  env=nenv) for key in CONSTANTS[1:]}
    chain.ordered(name, 'onset', values['onset'], 'cutoff', values['cutoff'], strict=True)


def apply(m, d, ctrl, force, state, *, group_slots, capacity, charge_limit, dump_limit, ambient, heat_capacity,
          conductance, onset, cutoff, device='reference'):
    candidate = force['actuator_force']
    slots = np.asarray(group_slots)
    result = chain.run(
        'regen_diversion', d.actuator_moment, d.qvel, candidate, slots, state['energy'], capacity, charge_limit,
        dump_limit, state['temperature'], timestep(m, candidate.dtype), ambient, heat_capacity, conductance, onset,
        cutoff, device=device)
    keep = listed(slots, candidate.shape[1])
    return ({'actuator_force': np.where(keep, result.actuator_force, candidate)},
            {'energy': result.energy, 'temperature': result.temperature,
             'unmet_force': np.where(keep, result.unmet_force, 0), 'shared_power': result.shared_power,
             'supply_power': result.supply_power, 'charge_power': result.charge_power,
             'dump_power': result.dump_power})
