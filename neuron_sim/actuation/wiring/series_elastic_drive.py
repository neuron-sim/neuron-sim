"""Force-stage member ``series_elastic_drive``: a motor rotor coupled to its load through a spring and damper.

Every actuator is a rotor coupled through a spring and damper to its load, the actuator coordinate (load
side as in ``drive_notch_response``). The law's actuator force is the motor torque request, clipped to
``motor_range`` (nu, 2); the force transmitted to the load replaces the actuator force. Constants ``gear``
(rotor travel per load travel), ``rotor_inertia``, ``stiffness``, ``damping`` (per actuator). State
``rotor_velocity`` and ``deflection`` (fed back on the next step; starting values with
``Options(initial=...)``), ``motor_torque`` and ``load_velocity`` (the operator's own load prediction; the
step integrates the load itself).
"""

from neuron_sim import ops
from neuron_sim.actuation.wiring.drive_notch_response import check_elastic, load, parameters
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ('M', 'qfrc_applied')
CONSTANTS = ('gear', 'rotor_inertia', 'stiffness', 'damping', 'motor_range')


def state(constants):
    return tuple((field, ('nu',), 'real') for field in ('rotor_velocity', 'deflection', 'motor_torque',
                                                         'load_velocity'))


def check(model, constants):
    """Refuse constants the insert cannot run with when the step is declared (``check_elastic``)."""
    check_elastic('series_elastic_drive', constants, model.nu)


def apply(m, d, ctrl, force, state, *, device='reference', **constants):
    request = force['actuator_force']
    dtype, nu = request.dtype, request.shape[1]
    velocity, invweight, applied = load(m, d, dtype)
    result = ops.run('series_elastic_drive', state['rotor_velocity'], state['deflection'], velocity, request, applied,
                     invweight, timestep(m, dtype), *parameters(constants, nu, dtype), device=device)
    return ({'actuator_force': result.qfrc_actuator},
            {'rotor_velocity': result.rotor_velocity, 'deflection': result.deflection,
             'motor_torque': result.motor_torque, 'load_velocity': result.qvel})
