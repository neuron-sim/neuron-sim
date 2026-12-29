"""PD law ``pd_elastic_force``: implicit load-force PID for series-elastic rotors on a coupled load.

Each rotor drives one degree of freedom (constant ``axis``, repeats allowed) through a gear and a spring
and damper. The law solves the rotors together with the joint inertia ``M`` and the held load
(``qfrc_applied`` plus the joint loads of ordinary actuation), clips the motor torque once, and adds the
joint force the springs transmit to ``qfrc_actuator``. Constants ``axis``, ``gear``, ``rotor_inertia``,
``stiffness``, ``damping`` (per rotor); optional ``torque_min``, ``torque_max``, ``ki``, ``backcalc``,
``integral_min``, ``integral_max``. Inputs per rotor (``ImplicitPD(initial=...)`` and ``Solver.write``):
``pd_elastic_force_target_force`` (load side), ``_kp`` and ``_kd``. State carried from step to step:
``pd_elastic_force_rotor_velocity``, ``_deflection`` (rotor angle minus signed gear times load angle,
from the spring rest) and ``_integral``; give the first two in ``ImplicitPD(initial=...)`` for a drive
that does not start at rest. Further state: ``_measured_force``, ``_motor_torque``, ``_saturated``,
``_actuator_force`` (rotor side), ``_load_force`` and ``_force`` (its joint force).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('M', 'qfrc_applied')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('axis', 'gear', 'rotor_inertia', 'stiffness', 'damping')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('torque_min', 'torque_max', 'ki', 'backcalc', 'integral_min', 'integral_max')
INPUTS = ('target_force', 'kp', 'kd')


def state(constants):
    rotors = (np.size(constants['axis']),)
    return (*((field, rotors, 'real') for field in INPUTS), ('rotor_velocity', rotors, 'real'),
            ('deflection', rotors, 'real'), ('integral', rotors, 'real'), ('measured_force', rotors, 'real'),
            ('motor_torque', rotors, 'real'), ('saturated', rotors, 'bool'), ('actuator_force', rotors, 'real'),
            ('load_force', rotors, 'real'), ('force', ('nv',), 'real'))


def check(model, constants):
    from neuron_sim.errors import OptionsError

    axis = np.asarray(constants['axis'])
    if axis.ndim != 1 or not axis.size or axis.dtype.kind not in 'iu' or np.any((axis < 0) | (axis >= model.nv)):
        raise OptionsError('actuation Options.pd_law: pd_law pd_elastic_force needs axis, one degree of freedom index '
                           'per rotor')
    # what the reference refuses at the step, refused here for every device (the kernel does not check them)
    name = 'pd_elastic_force'
    gear = chain.values(name, 'gear', constants['gear'])
    if np.any(gear == 0):
        chain.refuse(name, 'constant gear must be nonzero')
    chain.values(name, 'rotor_inertia', constants['rotor_inertia'], positive=True)
    for key in ('stiffness', 'damping'):
        chain.values(name, key, constants[key], nonnegative=True)
    for key in ('ki', 'backcalc'):
        chain.values(name, key, constants.get(key, 0), nonnegative=True)
    chain.bracket(name, 'torque_min', constants.get('torque_min', -np.inf), 'torque_max',
                  constants.get('torque_max', np.inf))
    chain.bracket(name, 'integral_min', constants.get('integral_min', -np.inf), 'integral_max',
                  constants.get('integral_max', np.inf), zero=True)


def apply(m, d, state, *, axis, gear, rotor_inertia, stiffness, damping, device='reference', **optional):
    result = ops.run('pd_elastic_force',
        pd_law.inertia(m, d), d.qvel, pd_law.held_load(d), state['rotor_velocity'], state['deflection'],
        np.asarray(axis), gear, rotor_inertia, stiffness, damping, state['target_force'], state['kp'], state['kd'],
        pd_law.timestep(m, d), integral=state['integral'], device=device, **optional)
    return ({'qfrc_actuator': d.qfrc_actuator + result.qfrc_actuator},
            {'rotor_velocity': result.rotor_velocity, 'deflection': result.deflection,
             'integral': result.next_integral, 'measured_force': result.measured_force,
             'motor_torque': result.motor_torque, 'saturated': result.saturated,
             'actuator_force': result.actuator_force, 'load_force': result.load_force,
             'force': result.qfrc_actuator})
