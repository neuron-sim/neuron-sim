"""Force-stage member ``winding_implicit_thermal``: backward-Euler DC winding with copper heating.

The law actuator force is the terminal voltage of each actuator's winding. Current and temperature are
solved together over the step (resistance ``resistance * (1 + temperature_coefficient * (T -
reference_temperature))``, ``inductance``, back EMF ``torque_constant * actuator_velocity``, heat
``capacity`` and ``conductance`` to ``ambient``); the force becomes the winding torque. State
``winding_implicit_thermal_current`` and ``_temperature`` (fed back on the next step; give the starting
temperature with ``Options(initial=...)``), ``_resistance``, ``_heat`` and ``_valid`` (an invalid slot
returns zero force and zero state; reset it before reuse).
"""

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ()
CONSTANTS = ('resistance', 'reference_temperature', 'temperature_coefficient', 'inductance', 'torque_constant',
             'ambient', 'capacity', 'conductance')


def state(constants):
    return (('current', ('nu',), 'real'), ('temperature', ('nu',), 'real'), ('resistance', ('nu',), 'real'),
            ('heat', ('nu',), 'real'), ('valid', ('nu',), 'bool'))


def check(model, constants):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant: all eight
    finite, scalar or per actuator (no environment axis); ``resistance`` and ``capacity`` positive,
    ``temperature_coefficient``, ``inductance``, ``torque_constant`` and ``conductance`` nonnegative. The operator
    marks every slot invalid for such a constant and returns zero torque and state, with no error."""
    positive, nonnegative = ('resistance', 'capacity'), ('temperature_coefficient', 'inductance',
                                                         'torque_constant', 'conductance')
    for key in CONSTANTS:
        chain.constant('winding_implicit_thermal', key, constants[key], (model.nu,), positive=key in positive,
                       nonnegative=key in nonnegative, env=False)


def apply(m, d, ctrl, force, state, *, device='reference', **constants):
    voltage = force['actuator_force']
    result = ops.run('winding_implicit_thermal', voltage, d.actuator_velocity, state['current'], state['temperature'],
                     timestep(m, voltage.dtype), **constants, device=device)
    return ({'actuator_force': result.torque},
            {'current': result.current, 'temperature': result.temperature, 'resistance': result.resistance,
             'heat': result.heat, 'valid': result.valid})
