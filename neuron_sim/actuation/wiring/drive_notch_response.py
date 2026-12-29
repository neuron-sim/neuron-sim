"""Force-stage member ``drive_notch_response``: notch-filtered motor request on a series-elastic drive.

Every actuator is a rotor coupled through a spring and damper to its load, the actuator coordinate. The
motor request is the law's actuator force; it is notch filtered (constants ``center_hz``,
``bandwidth_hz``; optional ``enabled`` bypasses the filter where false), clipped to ``motor_range``
(nu, 2), and drives the rotor. The load side is the actuator velocity, the inverse inertia
``J M^-1 J^T`` (diagonal) seen by each actuator and the applied joint force expressed as the actuator
force of equal load acceleration (``load``). The force transmitted to the load replaces the actuator
force. Constants ``gear`` (rotor travel per load travel), ``rotor_inertia``, ``stiffness``, ``damping``
(per actuator). State ``rotor_velocity``, ``deflection``, the filter ``history`` (x[-1], x[-2], y[-1],
y[-2]), ``filtered``, ``motor_torque`` and ``load_velocity`` (the operator's own load prediction; the step
integrates the load itself).

On the simulator the step runs the operator's kernel (built once per actuator count, launched port by port); on
cpu its NumPy reference.
"""

import functools
import types

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.primitives.support import reference as _support

STAGE = 'force'
READS = ('M', 'qfrc_applied')
CONSTANTS = ('gear', 'rotor_inertia', 'stiffness', 'damping', 'motor_range', 'center_hz', 'bandwidth_hz')
OPTIONAL = ('enabled',)


def state(constants):
    return (('rotor_velocity', ('nu',), 'real'), ('deflection', ('nu',), 'real'), ('history', ('nu', 4), 'real'),
            ('filtered', ('nu',), 'real'), ('motor_torque', ('nu',), 'real'), ('load_velocity', ('nu',), 'real'))


def load(m, d, dtype):
    """Load side per actuator: (velocity, inverse inertia, applied force) in the actuator coordinate."""
    moment = d.actuator_moment.astype(dtype, copy=False)
    mass = _support.full_m(m, d).astype(dtype, copy=False)
    response = np.linalg.solve(mass, moment.swapaxes(1, 2))
    invweight = np.maximum(np.einsum('env,evn->en', moment, response), 0)
    drift = (moment @ np.linalg.solve(mass, d.qfrc_applied.astype(dtype, copy=False)[..., None]))[..., 0]
    applied = np.divide(drift, invweight, out=np.zeros_like(drift), where=invweight > 0)
    return d.actuator_velocity.astype(dtype, copy=False), invweight.astype(dtype), applied.astype(dtype)


def parameters(constants, nu, dtype):
    """Per-actuator rows of the series-elastic constants and the (nu, 2) motor range."""
    rows = tuple(np.array(np.broadcast_to(np.asarray(constants[name], dtype=dtype), (nu,)))
                 for name in ('gear', 'rotor_inertia', 'stiffness', 'damping'))
    return (*rows, np.array(np.broadcast_to(np.asarray(constants['motor_range'], dtype=dtype), (nu, 2))))


def check_elastic(name, constants, nu):
    """Refuse series-elastic constants of the insert ``name`` that ``series_elastic_drive`` refuses: ``gear``,
    ``rotor_inertia``, ``stiffness``, ``damping`` finite and scalar or per actuator (no environment axis), with
    ``rotor_inertia`` positive and ``stiffness``, ``damping`` nonnegative; ``motor_range`` finite (nu, 2) with
    lower <= upper. Raises ``ns.errors.OptionsError``."""
    chain.constant(name, 'gear', constants['gear'], (nu,), env=False)
    chain.constant(name, 'rotor_inertia', constants['rotor_inertia'], (nu,), positive=True, env=False)
    for key in ('stiffness', 'damping'):
        chain.constant(name, key, constants[key], (nu,), nonnegative=True, env=False)
    motor_range = np.broadcast_to(chain.constant(name, 'motor_range', constants['motor_range'], (nu, 2), env=False),
                                  (nu, 2))
    chain.ordered(name, 'motor_range[:, 0]', motor_range[:, 0], 'motor_range[:, 1]', motor_range[:, 1])


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant: the elastic
    drive as ``check_elastic``; ``center_hz`` and ``bandwidth_hz`` scalar, per actuator or per environment and
    actuator (``nenv`` rows), finite, positive and below half the sampling rate (``value * timestep < 0.5``)."""
    name, nu = 'drive_notch_response', model.nu
    check_elastic(name, constants, nu)
    # what the reference refuses at the step, refused here for every device (the kernel does not check them)
    if 'enabled' in constants:
        chain.boolean(name, 'enabled', constants['enabled'])
        # what the reference refuses at the step (reference.py:56), refused here for every device: the mask is
        # scalar, per actuator or per environment and actuator, exactly (the kernel's launch broadcasts it)
        shape = np.shape(constants['enabled'])
        if shape not in ((), (nu,)) and not (len(shape) == 2 and shape[1] == nu and nenv in (None, shape[0])):
            rows = 'nenv' if nenv is None else nenv
            chain.refuse(name, f'constant enabled must be a scalar, (nu,) = ({nu},) or ({rows}, {nu}), got shape '
                               f'{shape}')
    timestep = float(model.opt.timestep)
    for key in ('center_hz', 'bandwidth_hz'):
        shape = np.shape(constants[key])
        if shape not in ((), (nu,)) and not (len(shape) == 2 and shape[1] == nu and nenv in (None, shape[0])):
            rows = 'nenv' if nenv is None else nenv
            chain.refuse(name, f'constant {key} must be a scalar, (nu,) = ({nu},) or ({rows}, {nu}), got shape {shape}')
        value = chain.constant(name, key, constants[key], shape, positive=True, env=False)
        if np.any(value * timestep >= 0.5):
            chain.refuse(name, f'constant {key} must be below half the sampling rate, {0.5 / timestep!r} Hz at '
                               f'timestep {timestep!r}, got {value[value * timestep >= 0.5].flat[0]!r}')


@functools.cache
def _kernel(nu):
    return ops.build('drive_notch_response', nu=nu)


def _launch(device, rotor_velocity, deflection, qvel, ctrl, qfrc_applied, load_invweight, timestep, gear,
            rotor_inertia, stiffness, damping, ctrlrange, *, center_hz, bandwidth_hz, history, enabled):
    """The kernel's outputs by output name, shaped as the reference's ((nenv, nu), ``history`` (nenv, nu, 4),
    ``coeff`` (nenv, nu, 5)): every per-actuator value broadcast over the environments and ``reset`` off."""
    nenv, nu = ctrl.shape
    shape = (nenv, nu)
    if not np.isfinite(load_invweight).all():
        raise ValueError('drive_notch_response: expected finite inverse load inertia')   # as the reference refuses
    outputs = ops.launch(
        _kernel(nu), device=device, rotor_velocity=rotor_velocity, deflection=deflection, qvel=qvel, ctrl=ctrl,
        qfrc_applied=qfrc_applied, load_invweight=load_invweight, timestep=np.broadcast_to(timestep, shape),
        gear=np.broadcast_to(gear, shape), rotor_inertia=np.broadcast_to(rotor_inertia, shape),
        stiffness=np.broadcast_to(stiffness, shape), damping=np.broadcast_to(damping, shape),
        ctrlrange=np.broadcast_to(ctrlrange, (*shape, 2)), center_hz=np.broadcast_to(center_hz, shape),
        bandwidth_hz=np.broadcast_to(bandwidth_hz, shape), history=history,
        enabled=np.broadcast_to(enabled, shape), reset=np.zeros(shape, dtype=bool))
    result = {}
    for name, value in outputs.items():
        value = value.reshape(*shape, -1).astype(ctrl.dtype)
        result[name] = value[..., 0] if value.shape[-1] == 1 else value
    return result


def apply(m, d, ctrl, force, state, *, center_hz, bandwidth_hz, enabled=True, device='reference', **constants):
    request = force['actuator_force']
    dtype, nu = request.dtype, request.shape[1]
    velocity, invweight, applied = load(m, d, dtype)
    arguments = (state['rotor_velocity'], state['deflection'], velocity, request, applied, invweight,
                 np.asarray(m.opt.timestep, dtype=dtype), *parameters(constants, nu, dtype))
    options = dict(center_hz=center_hz, bandwidth_hz=bandwidth_hz, history=state['history'],
                   enabled=np.asarray(enabled))
    if device != 'reference':
        result = types.SimpleNamespace(**_launch(device, *arguments, **options))
    else:
        result = ops.reference('drive_notch_response')(*arguments, **options)
    return ({'actuator_force': result.qfrc_actuator},
            {'rotor_velocity': result.rotor_velocity, 'deflection': result.deflection, 'history': result.history,
             'filtered': result.filtered_ctrl, 'motor_torque': result.motor_torque, 'load_velocity': result.qvel})
