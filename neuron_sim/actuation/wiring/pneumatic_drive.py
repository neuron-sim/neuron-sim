"""Force-stage member ``pneumatic_drive``: single-chamber pneumatic cylinders with supply and exhaust valves.

Every actuator is a cylinder of piston area ``piston_area`` on the actuator length. The law's actuator force
is the valve command (clipped to [-1, 1]: positive opens the supply port, negative the exhaust port).
Each step advances the chamber air from the actuator length of the previous step to the current one (the
first step after a start or reset uses the current length for both), and the end pressure against
``back_pressure`` gives the piston force, which replaces the actuator force; a chamber the operator finds
invalid keeps its state and gives no force. Constants ``dead_volume``, ``piston_area``, ``inlet_area``,
``exhaust_area``, ``supply_pressure``, ``supply_temperature``, ``exhaust_pressure``, ``back_pressure``;
optional ``ambient`` and ``conductance`` (wall heat transfer). State ``mass`` (kg) and ``temperature`` (K)
(fed back on the next step; give positive starting values with ``Options(initial=...)``: a zero mass is an
invalid chamber), ``pressure``, ``mass_in``, ``mass_out``, ``valid``, ``length`` and ``started``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ()
CONSTANTS = ('dead_volume', 'piston_area', 'inlet_area', 'exhaust_area', 'supply_pressure', 'supply_temperature',
             'exhaust_pressure', 'back_pressure')
OPTIONAL = ('ambient', 'conductance')


def state(constants):
    return (('mass', ('nu',), 'real'), ('temperature', ('nu',), 'real'), ('pressure', ('nu',), 'real'),
            ('mass_in', ('nu',), 'real'), ('mass_out', ('nu',), 'real'), ('valid', ('nu',), 'bool'),
            ('length', ('nu',), 'real'), ('started', (1,), 'bool'))


POSITIVE = ('piston_area', 'supply_pressure', 'supply_temperature', 'ambient')
NONNEGATIVE = ('dead_volume', 'inlet_area', 'exhaust_area', 'exhaust_pressure', 'back_pressure', 'conductance')
DEFAULTS = {'ambient': 293.15, 'conductance': 0.}


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant: each finite,
    scalar, per actuator or per environment (``nenv`` rows); ``piston_area``, ``supply_pressure``,
    ``supply_temperature`` and ``ambient`` positive, the others nonnegative. The operator marks a chamber with
    such a constant invalid and gives no force, so without this check the drive would give no force silently."""
    for key in POSITIVE + NONNEGATIVE:
        chain.constant('pneumatic_drive', key, constants.get(key, DEFAULTS.get(key)), (model.nu,),
                       positive=key in POSITIVE, nonnegative=key in NONNEGATIVE, env=nenv)


def apply(m, d, ctrl, force, state, *, device='reference', **constants):
    command = force['actuator_force']
    dtype = command.dtype
    length = d.actuator_length.astype(dtype, copy=False)
    start = np.where(state['started'][:, :1], state['length'], length)
    result = ops.run('pneumatic_drive', state['mass'], state['temperature'], command, start, length, d.actuator_moment,
                     timestep(m, dtype), **constants, device=device)
    return ({'actuator_force': result.actuator_force},
            {'mass': result.mass, 'temperature': result.temperature, 'pressure': result.pressure,
             'mass_in': result.mass_in, 'mass_out': result.mass_out, 'valid': result.valid, 'length': length,
             'started': np.ones(command.shape[0], bool)})
