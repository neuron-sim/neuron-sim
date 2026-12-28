"""Force-stage member ``variable_ratio_drive``: a variable-ratio transmission with a rate-limited ratio setter.

Every actuator is a motor driving its load through a transmission of signed ratio. The ratio slews from
its last value toward the input ``variable_ratio_drive_target`` (``Options(initial=...)`` and
``Solver.write``) at ``rise`` and ``fall`` per second within ``lower`` and ``upper``. The law's actuator
force is the motor command, limited by the motor envelope tables ``speed``, ``drive``, ``brake`` (nu, nk) at
the input shaft speed and passed through ``drive_efficiency`` / ``regen_efficiency``; the force at the
output replaces the actuator force. State ``ratio`` (fed back on the next step; it starts from
``Options(initial=...)`` and must lie within the bounds), ``motor_torque``, ``saturated``, ``shaft_power``,
``load_power``, ``adjustment_power`` and ``loss_power``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('rise', 'fall', 'lower', 'upper', 'speed', 'drive', 'brake', 'drive_efficiency', 'regen_efficiency')
INPUTS = ('target',)


def state(constants):
    return (('target', ('nu',), 'real'), ('ratio', ('nu',), 'real'), ('motor_torque', ('nu',), 'real'),
            ('saturated', ('nu',), 'bool'), ('shaft_power', ('nu',), 'real'), ('load_power', ('nu',), 'real'),
            ('adjustment_power', ('nu',), 'real'), ('loss_power', ('nu',), 'real'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant: ``rise`` and
    ``fall`` finite and nonnegative, ``lower <= upper`` finite, ``drive_efficiency`` and ``regen_efficiency`` in
    (0, 1], each scalar, per actuator or per environment; the motor tables ``speed``, ``drive`` and ``brake``
    finite (nu, k) with k >= 2, speed knots strictly increasing from zero, nonnegative torques and zero drive
    torque at the last (no-load) knot."""
    name, nu = 'variable_ratio_drive', model.nu
    for key in ('rise', 'fall'):
        chain.constant(name, key, constants[key], (nu,), nonnegative=True, env=nenv)
    lower, upper = (chain.constant(name, key, constants[key], (nu,), env=nenv) for key in ('lower', 'upper'))
    chain.ordered(name, 'lower', lower, 'upper', upper)
    for key in ('drive_efficiency', 'regen_efficiency'):
        chain.fraction(name, key, constants[key], (nu,), env=nenv)
    shape = np.shape(constants['speed'])
    if len(shape) != 2 or shape[0] != nu:
        chain.refuse(name, f'constant speed must have shape (nu, knots) = ({nu}, k), got shape {shape}')
    speed = chain.increasing(name, 'speed', chain.table(name, 'speed', constants['speed'], shape))
    if np.any(speed[:, 0] != 0):
        chain.refuse(name, 'constant speed knots must start at zero')
    drive = chain.table(name, 'drive', constants['drive'], shape, nonnegative=True)
    chain.table(name, 'brake', constants['brake'], shape, nonnegative=True)
    if np.any(drive[:, -1] != 0):
        chain.refuse(name, 'constant drive must be zero at the last (no-load) speed knot')


def apply(m, d, ctrl, force, state, *, rise, fall, lower, upper, speed, drive, brake, drive_efficiency,
          regen_efficiency, device='reference'):
    command = force['actuator_force']
    dtype = command.dtype
    speed, drive, brake = (np.asarray(table, dtype=dtype) for table in (speed, drive, brake))
    result = ops.run(
        'variable_ratio_drive', d.actuator_length.astype(dtype, copy=False),
        d.actuator_moment.astype(dtype, copy=False), d.qvel.astype(dtype, copy=False), command, state['ratio'],
        state['target'], timestep(m, dtype), rise, fall, lower, upper, speed, drive, brake, drive_efficiency,
        regen_efficiency, device=device)
    return ({'actuator_force': result.actuator_force},
            {'ratio': result.history, 'motor_torque': result.motor_torque, 'saturated': result.saturated,
             'shaft_power': result.shaft_power, 'load_power': result.load_power,
             'adjustment_power': result.adjustment_power, 'loss_power': result.loss_power})
