"""Force-stage member ``overrunning_drive``: a one-way, torque-limited coupling of a motor rotor to its load.

Every actuator is a rotor coupled to its load, the actuator coordinate (load side as in
``drive_notch_response``), by a freewheel. The law's actuator force is the motor torque on the rotor. The
coupling engages when the rotor catches up with the load in ``direction`` (+1 or -1 per actuator) and
transmits at most ``torque_limit``; the force transmitted to the load replaces the actuator force.
Constants ``gear`` (rotor velocity per load velocity), ``rotor_inertia``, ``direction``, ``torque_limit``
(per actuator); optional ``enabled`` releases the coupling where false. State ``rotor_velocity`` and
``engaged`` (fed back on the next step; starting values with ``Options(initial=...)``), ``impulse`` and
``load_velocity`` (the operator's own load prediction; the step integrates the load itself).
"""

import numpy as np

from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.drive_notch_response import load
from neuron_sim.actuation.wiring.motor_current import parameters, timestep

STAGE = 'force'
READS = ('M', 'qfrc_applied')
CONSTANTS = ('gear', 'rotor_inertia', 'direction', 'torque_limit')
OPTIONAL = ('enabled',)


def state(constants):
    return (('rotor_velocity', ('nu',), 'real'), ('engaged', ('nu',), 'bool'), ('impulse', ('nu',), 'real'),
            ('load_velocity', ('nu',), 'real'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant; each scalar
    or per actuator, with no environment axis: ``gear`` finite and not zero, ``rotor_inertia`` positive,
    ``torque_limit`` finite and nonnegative, ``direction`` +1 or -1; boolean ``enabled`` scalar, per actuator or
    per environment."""
    name, shape = 'overrunning_drive', (model.nu,)
    gear = chain.constant(name, 'gear', constants['gear'], shape, env=False)
    if np.any(gear == 0):
        chain.refuse(name, 'constant gear must not be zero')
    chain.constant(name, 'rotor_inertia', constants['rotor_inertia'], shape, positive=True, env=False)
    chain.constant(name, 'torque_limit', constants['torque_limit'], shape, nonnegative=True, env=False)
    direction = chain.constant(name, 'direction', constants['direction'], shape, env=False)
    if not np.all((direction == 1) | (direction == -1)):
        chain.refuse(name, f'constant direction must be +1 or -1, got {constants["direction"]!r}')
    # what the reference and the kernel's bind refuse at the step, refused here for every device (one message)
    chain.constant(name, 'enabled', chain.boolean(name, 'enabled', constants.get('enabled', True)), shape, env=nenv)


def apply(m, d, ctrl, force, state, *, gear, rotor_inertia, direction, torque_limit, enabled=True,
          device='reference'):
    motor = force['actuator_force']
    dtype, nu = motor.dtype, motor.shape[1]
    velocity, invweight, applied = load(m, d, dtype)
    gear, rotor_inertia, torque_limit = parameters(dtype, (nu,), gear, rotor_inertia, torque_limit)
    result = chain.run(
        'overrunning_drive', state['rotor_velocity'], velocity, motor, applied, invweight, state['engaged'],
        timestep(m, dtype), gear, rotor_inertia, np.array(np.broadcast_to(np.asarray(direction), (nu,))),
        torque_limit, enabled=np.asarray(enabled), device=device)
    return ({'actuator_force': result.qfrc_actuator},
            {'rotor_velocity': result.rotor_velocity, 'engaged': result.history, 'impulse': result.impulse,
             'load_velocity': result.qvel})
