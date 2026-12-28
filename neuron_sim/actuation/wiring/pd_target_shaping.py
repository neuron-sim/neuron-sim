"""PD law ``pd_target_shaping``: rate- and acceleration-limited actuator length references, then transmission PD.

Each step the law moves every enabled actuator's reference length from the last one toward its command
within the velocity and acceleration intervals, braking early enough to stop at the command, and drives
the actuator lengths toward the shaped references with implicit transmission PD, solved with the joint
inertia ``M`` and the held load (``qfrc_applied`` plus the joint loads of the actuators it does not drive).
The enabled actuators get the law's force in place of their ordinary force; ``qfrc_actuator`` is
recomputed through the standard transmission with the model's tendon and joint force limits and gravity
compensation (``pd_law.replace_forces``). Constants ``velocity_min``, ``velocity_max``,
``acceleration_min``, ``acceleration_max`` (intervals containing zero; scalar or per actuator); optional
``force_min``, ``force_max``. Inputs per actuator (``ImplicitPD(initial=...)`` and ``Solver.write``):
``pd_target_shaping_command``, ``_kp``, ``_kd`` and ``_enabled`` (false: the actuator keeps its ordinary
force and its reference holds). An actuator in a group turned off by ``opt.disableactuator`` is never enabled: it
gives zero force, as in ordinary actuation. State carried from step to step: ``pd_target_shaping_previous_length``,
``_previous_velocity`` (the last shaped reference) and ``_started`` (false: the reference starts at the
measured length at rest, as after ``Solver.reset``); further ``_target_length``, ``_target_velocity``
and ``_delta_qvel``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('M', 'actuator_velocity', 'qfrc_applied')
WRITES = ('actuator_force', 'qfrc_actuator')
CONSTANTS = ('velocity_min', 'velocity_max', 'acceleration_min', 'acceleration_max')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max')
INPUTS = ('command', 'kp', 'kd', 'enabled')


def state(constants):
    return (('command', ('nu',), 'real'), ('kp', ('nu',), 'real'), ('kd', ('nu',), 'real'),
            ('enabled', ('nu',), 'bool'), ('previous_length', ('nu',), 'real'),
            ('previous_velocity', ('nu',), 'real'), ('started', (1,), 'bool'), ('target_length', ('nu',), 'real'),
            ('target_velocity', ('nu',), 'real'), ('delta_qvel', ('nv',), 'real'))


def check(model, constants, nenv=None):
    """Refuse constants the law cannot run with when the step is declared: each interval finite and containing
    zero, scalar or per actuator (or per environment, with ``nenv`` rows); optional force bounds ordered."""
    from neuron_sim.errors import OptionsError

    shape = (len(pd_law.outputs(model)),)
    for key in CONSTANTS:
        value = chain.constant('pd_target_shaping', key, constants[key], shape, env=nenv)
        lower = key.endswith('_min')
        bad = value > 0 if lower else value < 0
        if bad.any():
            side = 'at most' if lower else 'at least'
            raise OptionsError(f'actuation Options.pd_law: pd_target_shaping constant {key} must be {side} zero (an '
                               'interval '
                               f'containing zero), got {value[bad].flat[0]!r}')
    low = chain.constant('pd_target_shaping', 'force_min', constants.get('force_min', -np.inf), shape, infinite='-',
                         env=nenv)
    high = chain.constant('pd_target_shaping', 'force_max', constants.get('force_max', np.inf), shape, infinite='+',
                          env=nenv)
    if np.any(low > high):
        raise OptionsError('actuation Options.pd_law: pd_target_shaping constants force_min must not exceed force_max')


def apply(m, d, state, *, velocity_min, velocity_max, acceleration_min, acceleration_max, device='reference', **bounds):
    slots = pd_law.outputs(m)
    # actuators of disabled groups give no force, so the law does not count on them
    enabled = state['enabled'] & pd_law.switched_on(m)
    result = ops.run('pd_target_shaping',
        pd_law.inertia(m, d), d.actuator_moment[:, slots], d.actuator_length[:, slots],
        d.actuator_velocity[:, slots], state['command'], state['previous_length'], state['previous_velocity'],
        state['kp'], state['kd'], pd_law.timestep(m, d), velocity_min, velocity_max, acceleration_min,
        acceleration_max, reset=~state['started'], enabled=enabled,
        qfrc_applied=pd_law.actuator_load(m, d, enabled), device=device, **bounds)
    previous_length, previous_velocity = result.history
    return (pd_law.replace_forces(m, d, enabled, result.actuator_force),
            {'previous_length': previous_length, 'previous_velocity': previous_velocity,
             'started': np.ones_like(state['started']), 'target_length': result.target_length,
             'target_velocity': result.target_velocity, 'delta_qvel': result.delta_qvel})
