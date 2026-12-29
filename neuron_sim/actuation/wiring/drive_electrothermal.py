"""Force-stage member ``drive_electrothermal``: DC windings with thermal derating on shared supply buses.

The law actuator force is the requested terminal voltage of each actuator. Constant ``group`` (nu,)
assigns each actuator to a supply bus (``source_voltage``, ``bus_resistance`` per bus; the bus count is
``max(group) + 1``). The voltage is clipped to the bus voltage of the last step, the winding
(``resistance``, ``inductance``, ``torque_constant``, ``current_limit`` scaled by the bus and by a linear
derating from ``onset`` to ``cutoff``) advances, and its copper heat warms the winding (``capacity``,
``conductance`` to ``ambient``). The operator owns the force of every actuator: it becomes
``torque_constant * current`` (zero for a disabled winding and on an invalid row). State
``drive_electrothermal_current``, ``_temperature`` (give the starting temperature, normally ``ambient``,
with ``Options(initial=...)``) and ``_bus_drop`` (per bus, source voltage minus bus voltage; zero: full
supply) are fed back on the next step; ``_copper_loss``, ``_electrical_power``, ``_bus_current`` and
``_bad`` report the step.
"""

import numpy as np

from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('group', 'resistance', 'inductance', 'torque_constant', 'current_limit', 'ambient', 'capacity',
             'conductance', 'onset', 'cutoff', 'source_voltage', 'bus_resistance')
OPTIONAL = ('enabled',)


def _buses(constants):
    return int(np.max(constants['group'])) + 1


def state(constants):
    buses = _buses(constants)
    return (('current', ('nu',), 'real'), ('temperature', ('nu',), 'real'), ('bus_drop', (buses,), 'real'),
            ('copper_loss', ('nu',), 'real'), ('electrical_power', ('nu',), 'real'),
            ('bus_current', (buses,), 'real'), ('bad', (1,), 'bool'))


def check(model, constants, nenv=None):
    from neuron_sim.errors import OptionsError

    group = np.asarray(constants['group'])
    if group.shape != (model.nu,) or group.dtype.kind not in 'iu' or np.any(group < 0):
        raise OptionsError('actuation Options.inserts: drive_electrothermal needs group as nu nonnegative bus indices')
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses them too):
    # the drive constants finite, scalar or per actuator, source_voltage and bus_resistance per bus (the operator
    # broadcasts them without an environment axis), with the signs below and onset below cutoff; enabled per
    # actuator or per environment
    name, nu, buses = 'drive_electrothermal', model.nu, (int(group.max()) + 1,)
    signs = dict(resistance=dict(positive=True), inductance=dict(nonnegative=True),
                 torque_constant=dict(nonnegative=True), current_limit=dict(nonnegative=True), ambient={},
                 capacity=dict(positive=True), conductance=dict(nonnegative=True), onset={}, cutoff={})
    drive = {key: chain.constant(name, key, constants[key], (nu,), env=False, **sign) for key, sign in signs.items()}
    chain.ordered(name, 'onset', drive['onset'].astype(np.float32), 'cutoff', drive['cutoff'].astype(np.float32),
                  strict=True)
    chain.constant(name, 'source_voltage', constants['source_voltage'], buses, positive=True, env=False)
    chain.constant(name, 'bus_resistance', constants['bus_resistance'], buses, nonnegative=True, env=False)
    chain.constant(name, 'enabled', np.asarray(constants.get('enabled', True), dtype=bool), (nu,), env=nenv)


def apply(m, d, ctrl, force, state, *, group, source_voltage, enabled=True, device='reference', **constants):
    voltage = force['actuator_force']
    dtype = voltage.dtype
    source = np.broadcast_to(np.asarray(source_voltage, dtype=dtype), state['bus_drop'].shape[1:])
    result = chain.run(
        'drive_electrothermal', d.actuator_moment, d.qvel, voltage, state['current'], state['temperature'],
        source - state['bus_drop'], np.asarray(group), timestep(m, dtype), source_voltage=source_voltage,
        enabled=np.asarray(enabled, dtype=bool), device=device, **constants)
    return ({'actuator_force': result.actuator_force},
            {'current': result.current, 'temperature': result.temperature, 'bus_drop': source - result.bus_voltage,
             'copper_loss': result.copper_loss, 'electrical_power': result.electrical_power,
             'bus_current': result.bus_current, 'bad': result.bad_env})
