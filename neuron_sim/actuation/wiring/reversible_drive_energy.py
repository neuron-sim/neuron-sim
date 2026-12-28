"""Force-stage member ``reversible_drive_energy``: geared motor rotors with a reversible gearbox, in joules.

Every actuator drives a rotor (``inertia``, ``gear`` = rotor speed / output speed) through a gearbox with
``drive_efficiency`` and ``backdrive_efficiency``; the law actuator force is the motor torque on the rotor.
Input ``reversible_drive_energy_external_torque`` (N m on each output; ``Options(initial=...)`` and
``Solver.write``; zero: free output) loads the gearbox. The actuator force itself is not changed: the
rotor is a drivetrain of its own, advanced over the timestep. State ``reversible_drive_energy_rotor_velocity``
is fed back on the next step; ``_load_torque`` (the reaction on the rotor), ``_motor_work``, ``_load_work``,
``_kinetic_change``, ``_transmission_loss`` and ``_recoverable_energy`` (joules, the latter capped by optional
``recovery_limit``) report the step.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ()
CONSTANTS = ('inertia', 'gear', 'drive_efficiency', 'backdrive_efficiency')
OPTIONAL = ('recovery_limit',)
INPUTS = ('external_torque',)


def state(constants):
    return tuple((field, ('nu',), 'real') for field in (
        'external_torque', 'rotor_velocity', 'load_torque', 'motor_work', 'load_work', 'kinetic_change',
        'transmission_loss', 'recoverable_energy'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant; each scalar,
    per actuator or per environment: ``inertia`` positive, ``gear`` finite and not zero, ``recovery_limit``
    nonnegative (+inf allowed), ``drive_efficiency`` and ``backdrive_efficiency`` in (0, 1]."""
    name, shape = 'reversible_drive_energy', (model.nu,)
    chain.constant(name, 'inertia', constants['inertia'], shape, positive=True, env=nenv)
    gear = chain.constant(name, 'gear', constants['gear'], shape, env=nenv)
    if np.any(gear == 0):
        chain.refuse(name, 'constant gear must not be zero')
    chain.constant(name, 'recovery_limit', constants.get('recovery_limit', np.inf), shape, nonnegative=True,
                   infinite='+', env=nenv)
    for key in ('drive_efficiency', 'backdrive_efficiency'):
        chain.fraction(name, key, constants[key], shape, env=nenv)


def apply(m, d, ctrl, force, state, *, inertia, gear, drive_efficiency, backdrive_efficiency, device='reference',
          **limit):
    motor = force['actuator_force']
    result = ops.run('reversible_drive_energy', state['rotor_velocity'], motor, state['external_torque'],
                     timestep(m, motor.dtype), inertia, gear, drive_efficiency, backdrive_efficiency, **limit,
                     device=device)
    return ({'actuator_force': motor},
            {'rotor_velocity': result.rotor_velocity, 'load_torque': result.load_torque,
             'motor_work': result.motor_work, 'load_work': result.load_work,
             'kinetic_change': result.kinetic_change, 'transmission_loss': result.transmission_loss,
             'recoverable_energy': result.recoverable_energy})
