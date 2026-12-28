"""Force-stage member ``dual_encoder_elastic``: series-elastic drive with dual-encoder load feedback.

Every actuator is a rotor coupled through a spring and damper to its load, the actuator coordinate (load
side as in ``drive_notch_response``). The base motor command is the law's actuator force. Inputs per
actuator and side (rotor, load), written each step with ``Solver.write``: ``dual_encoder_elastic_angle``,
``dual_encoder_elastic_stamp`` (sample time) and ``dual_encoder_elastic_fresh`` (sample valid), and per
actuator ``dual_encoder_elastic_target_load``. With a rate from two consecutive fresh pairs, the load
feedback ``gain`` corrects the command toward the target load; the command is clipped to ``motor_range``.
The force transmitted to the load replaces the actuator force. Constants ``zero`` (nu, 2) encoder
offsets, ``gain``, ``gear``, ``rotor_inertia``, ``stiffness``, ``damping`` (per actuator), ``motor_range``
(nu, 2). State: the encoder watermark (``encoder_angle``, ``encoder_time``, ``encoder_paired``,
``started``), ``rotor_velocity``, ``deflection``, the observation (``observed_valid``, ``observed_load``),
``unlimited`` (the command before clipping) and ``load_velocity`` (the operator's own load prediction).
"""

import numpy as np

from neuron_sim.actuation.drives.dual_encoder_elastic.reference import EncoderState
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.drive_notch_response import check_elastic, load, parameters

STAGE = 'force'
READS = ('M', 'qfrc_applied')
CONSTANTS = ('zero', 'gain', 'gear', 'rotor_inertia', 'stiffness', 'damping', 'motor_range')
INPUTS = ('angle', 'stamp', 'fresh', 'target_load')


def state(constants):
    return (('angle', ('nu', 2), 'real'), ('stamp', ('nu', 2), 'real'), ('fresh', ('nu', 2), 'bool'),
            ('target_load', ('nu',), 'real'), ('encoder_angle', ('nu', 2), 'real'),
            ('encoder_time', ('nu', 2), 'real'), ('encoder_paired', ('nu',), 'bool'), ('started', (1,), 'bool'),
            ('rotor_velocity', ('nu',), 'real'), ('deflection', ('nu',), 'real'),
            ('observed_valid', ('nu',), 'bool'), ('observed_load', ('nu',), 'real'),
            ('unlimited', ('nu',), 'real'), ('load_velocity', ('nu',), 'real'))


def check(model, constants):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant: the elastic
    drive as ``check_elastic``, with ``gear`` not zero; ``zero`` finite of shape (nu, 2) exactly; ``gain``
    finite and nonnegative, scalar or per actuator."""
    name, nu = 'dual_encoder_elastic', model.nu
    check_elastic(name, constants, nu)
    gear = chain.constant(name, 'gear', constants['gear'], (nu,), env=False)
    if np.any(gear == 0):
        chain.refuse(name, 'constant gear must not be zero')
    chain.table(name, 'zero', constants['zero'], (nu, 2))
    chain.constant(name, 'gain', constants['gain'], (nu,), nonnegative=True, env=False)


def apply(m, d, ctrl, force, state, *, zero, gain, device='reference', **constants):
    request = force['actuator_force']
    dtype, nu = request.dtype, request.shape[1]
    velocity, invweight, applied = load(m, d, dtype)
    gear, rotor_inertia, stiffness, damping, motor_range = parameters(constants, nu, dtype)
    started = state['started'][:, 0, None, None]
    encoder = EncoderState(state['encoder_angle'], np.where(started, state['encoder_time'], -np.inf).astype(dtype),
                           state['encoder_paired'])
    result = chain.run(
        'dual_encoder_elastic', state['angle'], state['stamp'], state['fresh'], np.asarray(zero, dtype=dtype),
        state['rotor_velocity'], state['deflection'], velocity, request, state['target_load'],
        np.array(np.broadcast_to(np.asarray(gain, dtype=dtype), (nu,))), applied, invweight,
        np.asarray(m.opt.timestep, dtype=dtype), gear, rotor_inertia, stiffness, damping, motor_range,
        encoder, device=device)
    if device == 'reference':
        observation, response = result.observation, result.response
        outputs = (response.qfrc_actuator, observation.state.angle, observation.state.time, observation.state.paired,
                   response.rotor_velocity, response.deflection, observation.valid, observation.load_torque,
                   result.unlimited, response.qvel)
    else:
        # the kernel writes the result's fields flat, its flags as float32 0/1
        outputs = (result.qfrc_actuator, result.next_angle, result.next_time, result.paired.astype(bool),
                   result.next_rotor_velocity, result.next_deflection, result.usable.astype(bool),
                   result.load_torque, result.unlimited, result.next_qvel)
    (motor_load, angle, stamp, paired, rotor_velocity, deflection, valid, observed_load, unlimited,
     load_velocity) = outputs
    return ({'actuator_force': motor_load},
            {'encoder_angle': angle, 'encoder_time': stamp, 'encoder_paired': paired,
             'started': np.ones(request.shape[0], bool), 'rotor_velocity': rotor_velocity,
             'deflection': deflection, 'observed_valid': valid, 'observed_load': observed_load,
             'unlimited': unlimited, 'load_velocity': load_velocity})
