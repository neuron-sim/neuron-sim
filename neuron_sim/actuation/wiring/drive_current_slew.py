"""Force-stage member ``drive_current_slew``: DC windings with asymmetric current slew limits.

The law actuator force is the commanded terminal voltage (as for ``motor_current``). The winding
current moves toward the circuit's current at most ``rise`` / ``fall`` amperes per second; the force is
``torque_constant * current``. State ``drive_current_slew_history`` (the last actual current, fed back on
the next step), ``_current`` (the delivered current; zero on disabled windings) and ``_voltage``.

On the simulator the step runs the operator's kernel (built once per actuator and joint count, launched port by
port); on cpu its NumPy reference.
"""

import functools
import types

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import check_winding, parameters, timestep

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('resistance', 'inductance', 'torque_constant', 'voltage_limit', 'current_limit', 'rise', 'fall')
OPTIONAL = ('enabled',)


def state(constants):
    return (('history', ('nu',), 'real'), ('current', ('nu',), 'real'), ('voltage', ('nu',), 'real'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant: the winding
    as ``motor_current.check_winding``; ``rise`` and ``fall`` finite and nonnegative, scalar, per actuator or
    per environment."""
    name = 'drive_current_slew'
    check_winding(name, constants, model.nu)
    for key in ('rise', 'fall'):
        chain.constant(name, key, constants[key], (model.nu,), nonnegative=True, env=nenv)
    # what the reference refuses at the step, refused here for every device (the kernel's launch refuses it too):
    # an enabled mask that does not broadcast to (nenv, nu)
    chain.constant(name, 'enabled', np.asarray(constants.get('enabled', True), dtype=bool), (model.nu,), env=nenv)


@functools.cache
def _kernel(nu, nv):
    return ops.build('drive_current_slew', nu, nv)


def _launch(device, actuator_moment, qvel, voltage, previous, dt, motor, rise, fall, enabled):
    """The kernel's outputs as (nenv, -1) arrays by output name: the ports are the reference's arguments with
    every per-actuator value broadcast over the environments and ``reset`` off."""
    nenv, nu, nv = actuator_moment.shape
    active = np.broadcast_to(enabled, (nenv, nu))
    limit = np.broadcast_to(motor[-1], (nenv, nu))[active]
    start = previous[active]
    if not (np.isfinite(qvel).all() and all(np.isfinite(value[active]).all() for value in (actuator_moment, voltage))
            and np.isfinite(start).all() and np.all((-limit <= start) & (start <= limit))):
        # as the reference refuses (its winding and slew steps)
        raise ValueError('drive_current_slew: expected finite inputs and finite in-range history')
    names = ('timestep', 'resistance', 'inductance', 'torque_constant', 'voltage_limit', 'current_limit', 'rise',
             'fall', 'enabled', 'reset')
    values = (dt, *motor, rise, fall, enabled, False)
    ports = {name: np.broadcast_to(value, (nenv, nu)) for name, value in zip(names, values, strict=True)}
    outputs = ops.launch(_kernel(nu, nv), device=device, actuator_moment=actuator_moment, qvel=qvel,
                         voltage=voltage, previous=previous, **ports)
    return {name: value.reshape(nenv, -1).astype(voltage.dtype) for name, value in outputs.items()}


def apply(m, d, ctrl, force, state, *, resistance, inductance, torque_constant, voltage_limit, current_limit,
          rise, fall, enabled=True, device='reference'):
    voltage = force['actuator_force']
    dtype, nu = voltage.dtype, voltage.shape[1]
    motor = parameters(dtype, (nu,), resistance, inductance, torque_constant, voltage_limit, current_limit)
    if device != 'reference':
        result = types.SimpleNamespace(**_launch(device, d.actuator_moment, d.qvel, voltage, state['history'],
                                                 timestep(m, dtype), motor, rise, fall,
                                                 np.asarray(enabled, dtype=bool)))
    else:
        result = ops.reference('drive_current_slew')(d.actuator_moment, d.qvel, voltage, state['history'],
                                                     timestep(m, dtype), *motor, rise, fall,
                                                     enabled=np.asarray(enabled, dtype=bool), reset=False)
    return ({'actuator_force': result.actuator_force},
            {'history': result.history, 'current': result.current, 'voltage': result.voltage})
