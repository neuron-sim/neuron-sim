"""Force-stage member ``drive_speed_loop``: a sampled speed PI loop over a DC motor winding.

The law actuator force is the target shaft speed of each actuator (``actuator_force = gain * ctrl``
makes ``ctrl`` the speed target for a unit-gain actuator). Every ``period`` steps the PI loop (``kp``,
``ki``, ``backcalc``, ``integral_limit``) samples the speed error and requests a current within the
speed-dependent and supply limits; the winding (``resistance``, ``inductance``, ``torque_constant``,
``voltage_limit``, ``current_limit``) advances every step and its torque replaces the force. State
``drive_speed_loop_remaining`` (steps to the next sample; zero samples at once), ``_integral``,
``_unlimited_current``, ``_current_request`` and ``_current`` are fed back on the next step;
``_sampled`` and ``_voltage`` report the step.

On the simulator the step runs the operator's kernel (built once per actuator and joint count, launched port by
port; its ``period`` and ``remaining`` ports are int32); on cpu its NumPy reference.
"""

import functools

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.drives.drive_speed_loop.reference import State
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('period', 'kp', 'ki', 'backcalc', 'integral_limit', 'speed_limit', 'resistance', 'inductance',
             'torque_constant', 'voltage_limit', 'current_limit')
OPTIONAL = ('enabled',)
HISTORY = ('integral', 'unlimited_current', 'current_request', 'current')


def state(constants):
    return (('remaining', ('nu',), 'int'), *((field, ('nu',), 'real') for field in HISTORY),
            ('sampled', ('nu',), 'bool'), ('voltage', ('nu',), 'real'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant: integer
    ``period`` of at least one step, scalar, per actuator or per environment; every other constant finite and
    nonnegative, scalar or per actuator (no environment axis), with ``speed_limit`` and ``resistance``
    positive."""
    name, shape = 'drive_speed_loop', (model.nu,)
    chain.integer(name, 'period', constants['period'], shape, minimum=1, env=nenv)
    for key in CONSTANTS[1:]:
        chain.constant(name, key, constants[key], shape, nonnegative=True,
                       positive=key in ('speed_limit', 'resistance'), env=False)


@functools.cache
def _kernel(nu, nv):
    return ops.build('drive_speed_loop', nu=nu, nv=nv)


def _launch(device, actuator_moment, qvel, target_velocity, dt, *, period, state, enabled, **constants):
    """The kernel's outputs as (nenv, nu) arrays by output name (``remaining`` in the state's integer dtype,
    ``sampled`` boolean): every constant broadcast over the environments, the timestep per environment."""
    nenv, nu, nv = actuator_moment.shape
    if np.any(np.asarray(period) > np.iinfo(np.int32).max) or np.any(state['remaining'] > np.iinfo(np.int32).max):
        raise NotImplementedError('drive_speed_loop: the kernel holds period and remaining in int32; a period above '
                                  f'{np.iinfo(np.int32).max} steps runs on cpu only')
    if not all(np.isfinite(value).all() for value in (target_velocity, *(state[field] for field in HISTORY))):
        raise ValueError('drive_speed_loop: expected finite speed targets and history')   # as the reference refuses
    if np.any(state['remaining'] < 0) or np.any(state['remaining'] >= period):
        raise ValueError('drive_speed_loop: invalid sampling countdown')   # as the reference refuses
    ports = {name: np.broadcast_to(value, (nenv, nu)) for name, value in (*constants.items(), ('period', period),
                                                                         ('enabled', enabled))}
    outputs = ops.launch(_kernel(nu, nv), device=device, actuator_moment=actuator_moment, qvel=qvel,
                         target_velocity=target_velocity, timestep=np.broadcast_to(dt, (nenv,)),
                         **{field: state[field] for field in ('remaining', *HISTORY)}, **ports)
    dtypes = {'remaining': state['remaining'].dtype, 'sampled': bool}
    return {name: value.reshape(nenv, -1).astype(dtypes.get(name, target_velocity.dtype))
            for name, value in outputs.items()}


def apply(m, d, ctrl, force, state, *, period, enabled=True, device='reference', **constants):
    candidate = force['actuator_force']
    if device != 'reference':
        result = _launch(device, d.actuator_moment, d.qvel, candidate, timestep(m, candidate.dtype),
                         period=np.asarray(period), state=state, enabled=np.asarray(enabled, dtype=bool), **constants)
        return ({'actuator_force': result['actuator_force']},
                {name: result[name] for name in ('remaining', *HISTORY, 'sampled', 'voltage')})
    previous = State(state['remaining'].astype(np.int64), *(state[field] for field in HISTORY))
    result = ops.reference('drive_speed_loop')(
        d.actuator_moment, d.qvel, candidate, timestep(m, candidate.dtype), period=np.asarray(period),
        state=previous, enabled=np.asarray(enabled, dtype=bool), **constants)
    return ({'actuator_force': result.actuator_force},
            {**dict(zip(State._fields, result.state, strict=True)), 'sampled': result.sampled,
             'voltage': result.voltage})
