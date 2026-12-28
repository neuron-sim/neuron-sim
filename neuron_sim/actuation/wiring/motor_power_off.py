"""Force-stage member ``motor_power_off``: DC windings that can be powered off, shorted or left open.

The law actuator force is the commanded terminal voltage (as for ``motor_current``). Input
``motor_power_off_off`` (per actuator, ``Solver.write``; zero: powered) switches a winding off; an
off winding follows constant ``terminal_mode`` (0 open, 1 shorted; scalar or per actuator). The force
is the step's mean torque. State ``motor_power_off_current`` (fed back on the next step) and the
step's energies ``_mechanical_work``, ``_copper_loss``, ``_supplied_energy``, ``_returned_energy``.

On the simulator the step runs the operator's kernel (built once per actuator and joint count, launched port by
port); on cpu its NumPy reference.
"""

import functools
import types

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import check_winding, timestep

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('resistance', 'inductance', 'torque_constant', 'bus_voltage', 'terminal_mode')
INPUTS = ('off',)


def state(constants):
    return (('off', ('nu',), 'bool'), ('current', ('nu',), 'real'), ('mechanical_work', ('nu',), 'real'),
            ('copper_loss', ('nu',), 'real'), ('supplied_energy', ('nu',), 'real'),
            ('returned_energy', ('nu',), 'real'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant:
    ``resistance`` positive, ``inductance`` and ``bus_voltage`` nonnegative, ``torque_constant`` finite, each
    scalar or per actuator (no environment axis); integer ``terminal_mode`` 0 (open) or 1 (short), scalar, per
    actuator or per environment."""
    name, shape = 'motor_power_off', (model.nu,)
    check_winding(name, constants, model.nu, ('resistance', 'inductance', 'torque_constant'))
    chain.constant(name, 'bus_voltage', constants['bus_voltage'], shape, nonnegative=True, env=False)
    chain.integer(name, 'terminal_mode', constants['terminal_mode'], shape, minimum=0, maximum=1, env=nenv)


@functools.cache
def _kernel(nu, nv):
    return ops.build('motor_power_off', nu=nu, nv=nv)


def _launch(device, actuator_moment, qvel, voltage, previous, dt, resistance, inductance, torque_constant,
            bus_voltage, enabled, terminal_mode):
    """The kernel's outputs as (nenv, -1) arrays by output name: every per-actuator value broadcast over the
    environments, the timestep per environment."""
    nenv, nu, nv = actuator_moment.shape
    if not all(np.isfinite(value).all() for value in (actuator_moment, qvel, voltage, previous)):
        raise ValueError('motor_power_off: expected finite circuit inputs')   # as the reference refuses
    axes = {name: np.broadcast_to(value, (nenv, nu)) for name, value in (
        ('resistance', resistance), ('inductance', inductance), ('torque_constant', torque_constant),
        ('bus_voltage', bus_voltage), ('enabled', enabled), ('terminal_mode', terminal_mode))}
    outputs = ops.launch(_kernel(nu, nv), device=device, actuator_moment=actuator_moment, qvel=qvel, voltage=voltage,
                         previous=previous, timestep=np.broadcast_to(dt, (nenv,)), **axes)
    return {name: value.reshape(nenv, -1).astype(voltage.dtype) for name, value in outputs.items()}


def apply(m, d, ctrl, force, state, *, resistance, inductance, torque_constant, bus_voltage, terminal_mode,
          device='reference'):
    voltage = force['actuator_force']
    arguments = (d.actuator_moment, d.qvel, voltage, state['current'], timestep(m, voltage.dtype), resistance,
                 inductance, torque_constant, bus_voltage, ~state['off'], np.asarray(terminal_mode))
    if device != 'reference':
        result = types.SimpleNamespace(**_launch(device, *arguments))
    else:
        result = ops.reference('motor_power_off')(*arguments)
    return ({'actuator_force': result.actuator_force},
            {'current': result.history, 'mechanical_work': result.mechanical_work,
             'copper_loss': result.copper_loss, 'supplied_energy': result.supplied_energy,
             'returned_energy': result.returned_energy})
