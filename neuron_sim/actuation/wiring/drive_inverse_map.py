"""Ctrl-stage member ``drive_inverse_map``: the control that best produces a torque target.

The working control is the torque target per actuator. The drive map (constants ``speed`` (nu, ns),
``command`` (nu, nc), ``torque`` (nu, ns, nc)) is inverted at the actuator velocity, within the slew limits
from the control applied in the previous step (state ``drive_inverse_map_previous``; it must lie on an
enabled command interval: zero, or ``Options(initial=...)``). The chosen command becomes the control the
law sees. Optional constants ``valid`` (enabled command intervals), ``rise``, ``fall`` (control units per
second). State ``torque`` (the map's torque at the command) and ``error`` (target minus that torque).
"""

import numpy as np

from neuron_sim.actuation.wiring import chain

STAGE = 'ctrl'
READS = ('actuator_velocity',)
CONSTANTS = ('speed', 'command', 'torque')
OPTIONAL = ('valid', 'rise', 'fall')


def state(constants):
    return (('previous', ('nu',), 'real'), ('torque', ('nu',), 'real'), ('error', ('nu',), 'real'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant: ``speed``
    (nu, ns) and ``command`` (nu, nc) finite, at least two strictly increasing knots per actuator; ``torque``
    finite (nu, ns, nc); optional boolean ``valid`` broadcasting to (nu, nc - 1); optional ``rise`` and ``fall``
    finite and nonnegative, scalar, per actuator or per environment."""
    name, nu = 'drive_inverse_map', model.nu
    axes = []
    for key in ('speed', 'command'):
        shape = np.shape(constants[key])
        if len(shape) != 2 or shape[0] != nu:
            chain.refuse(name, f'constant {key} must have shape (nu, knots) = ({nu}, k), got shape {shape}')
        axes.append(chain.increasing(name, key, chain.table(name, key, constants[key], shape)))
    chain.table(name, 'torque', constants['torque'], (nu, axes[0].shape[1], axes[1].shape[1]))
    if 'valid' in constants:
        valid = np.asarray(constants['valid'])
        try:
            fits = valid.dtype == np.bool_ and np.broadcast_shapes(valid.shape, (nu, axes[1].shape[1] - 1)) == (
                nu, axes[1].shape[1] - 1)
        except ValueError:
            fits = False
        if not fits:
            chain.refuse(name, f'constant valid must be boolean and broadcast to ({nu}, {axes[1].shape[1] - 1}), '
                               f'got {valid.dtype} of shape {valid.shape}')
    for key in ('rise', 'fall'):
        if constants.get(key) is not None:
            chain.constant(name, key, constants[key], (nu,), nonnegative=True, env=nenv)


def apply(m, d, ctrl, force, state, *, speed, command, torque, device='reference', **optional):
    dtype = ctrl.dtype
    speed, command, torque = (np.asarray(value, dtype=dtype) for value in (speed, command, torque))
    result = chain.run(
        'drive_inverse_map', d.actuator_velocity.astype(dtype, copy=False), ctrl, state['previous'], speed, command,
        torque, dt=np.asarray(m.opt.timestep, dtype=dtype), device=device, **optional)
    return {'ctrl': result.ctrl}, {'previous': result.ctrl, 'torque': result.actuator_force,
                                   'error': result.residual}
