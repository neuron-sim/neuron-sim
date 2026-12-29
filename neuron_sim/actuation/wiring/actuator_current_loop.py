"""Force-stage member ``actuator_current_loop``: PI current control of DC windings.

The target current of each actuator is its law force over ``torque_constant`` (zero where the constant
is zero). A PI controller with back-EMF compensation sets the winding voltage within ``bus_voltage``;
the winding current over the step gives the force ``torque_constant * current``. State
``actuator_current_loop_current`` and ``_integral`` (volts; fed back on the next step), ``_voltage``
(terminal voltage) and ``_saturated``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import check_winding, parameters, timestep

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('resistance', 'inductance', 'torque_constant', 'voltage_limit', 'current_limit', 'bus_voltage',
             'kp', 'ki', 'backcalc')
OPTIONAL = ('enabled',)


def state(constants):
    return (('current', ('nu',), 'real'), ('integral', ('nu',), 'real'), ('voltage', ('nu',), 'real'),
            ('saturated', ('nu',), 'bool'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant: the winding
    as ``motor_current.check_winding``; ``kp``, ``ki``, ``backcalc`` and ``bus_voltage`` finite and
    nonnegative, scalar, per actuator or per environment."""
    name = 'actuator_current_loop'
    check_winding(name, constants, model.nu)
    for key in ('kp', 'ki', 'backcalc', 'bus_voltage'):
        chain.constant(name, key, constants[key], (model.nu,), nonnegative=True, env=nenv)
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses it too, with
    # another message): enabled (taken as a boolean mask) broadcasting to (nenv, nu)
    enabled = np.asarray(constants.get('enabled', True), dtype=bool)
    chain.constant(name, 'enabled', enabled.astype(np.float64), (model.nu,), env=nenv)


def apply(m, d, ctrl, force, state, *, resistance, inductance, torque_constant, voltage_limit, current_limit,
          bus_voltage, kp, ki, backcalc, enabled=True, device='reference'):
    candidate = force['actuator_force']
    dtype, nu = candidate.dtype, candidate.shape[1]
    resistance, inductance, constant, voltage_limit, current_limit = parameters(
        dtype, (nu,), resistance, inductance, torque_constant, voltage_limit, current_limit)
    target = np.divide(candidate, constant, out=np.zeros_like(candidate), where=constant != 0)
    result = ops.run('actuator_current_loop', d.actuator_moment, d.qvel, target, state['current'], state['integral'],
                     timestep(m, dtype), resistance, inductance, constant, voltage_limit, current_limit, bus_voltage,
                     kp, ki, backcalc, np.asarray(enabled, dtype=bool), device=device)
    return ({'actuator_force': result.actuator_force},
            {'current': result.current, 'integral': result.next_integral, 'voltage': result.voltage,
             'saturated': result.saturated})
