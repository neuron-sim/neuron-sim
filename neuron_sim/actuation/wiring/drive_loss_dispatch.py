"""Force-stage member ``drive_loss_dispatch``: minimum-loss split of a shaft load among drives.

Actuator ``actuator`` is the shared shaft: its law force is the requested load and its
``actuator_velocity`` the shaft speed. The drives (rows of ``torque_knots`` and ``loss_knots``) share
that shaft with unit arms; the shaft actuator's force becomes the load they deliver, the other actuators
keep their force. State ``drive_loss_dispatch_motor_torque`` (per drive) and, per environment,
``_loss`` and ``_unmet``.

On the simulator the step runs the operator's kernel (built once per drive and knot count, launched port by
port); a batch the kernel marks invalid (inputs the reference refuses) is refused with ``ValueError``, as the
reference refuses it. On cpu the NumPy reference runs.
"""

import functools
import types

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain

STAGE = 'force'
READS = ()
CONSTANTS = ('actuator', 'torque_knots', 'loss_knots', 'drive_efficiency', 'regen_efficiency', 'lower', 'upper')
OPTIONAL = ('enabled',)


def state(constants):
    return (('motor_torque', (len(np.asarray(constants['torque_knots'])),), 'real'),
            ('loss', (1,), 'real'), ('unmet', (1,), 'real'))


def check(model, constants, nenv=None, dtype=None):
    from neuron_sim.errors import OptionsError

    actuator = constants['actuator']
    if not isinstance(actuator, (int, np.integer)) or isinstance(actuator, bool) or not 0 <= actuator < model.nu:
        raise OptionsError('actuation Options.inserts: drive_loss_dispatch needs actuator, the index of the shaft '
                           'actuator')
    # what the reference refuses at the step, refused here for every device (the kernel marks those environments
    # invalid, so apply raises at the step there): real finite tables of matching (drives, knots) shape, the knots
    # strictly increasing through zero, the losses nonnegative and convex; limits, efficiencies and enabled
    # broadcasting to (nenv, drives); lower <= 0 <= upper inside the table; efficiencies in (0, 1]. The table
    # comparisons are made in the Sim precision, as the reference makes them (float32 when dtype is not given).
    name, dtype = 'drive_loss_dispatch', np.float32 if dtype is None else dtype
    for key in ('torque_knots', 'loss_knots', 'lower', 'upper', 'drive_efficiency', 'regen_efficiency'):
        if np.asarray(constants[key]).dtype.kind not in 'fiu':
            chain.refuse(name, f'constant {key} must be real, got dtype {np.asarray(constants[key]).dtype}')
    knots = chain.values(name, 'torque_knots', constants['torque_knots'])
    if knots.ndim != 2 or knots.shape[1] < 2 or np.shape(constants['loss_knots']) != knots.shape:
        chain.refuse(name, f'constants torque_knots and loss_knots must be (drives, knots) tables of one shape with '
                           f'at least two knots, got shapes {knots.shape} and {np.shape(constants["loss_knots"])}')
    losses = chain.values(name, 'loss_knots', constants['loss_knots'])
    knots, losses = knots.astype(dtype), losses.astype(dtype)
    width = np.diff(knots)
    if np.any(width <= 0) or not (knots == 0).any(axis=1).all():
        chain.refuse(name, 'constant torque_knots must increase strictly along each row and include zero')
    if np.any(losses < 0):
        chain.refuse(name, f'constant loss_knots must be nonnegative, got {losses[losses < 0].flat[0]!r}')
    with np.errstate(all='ignore'):
        if np.any(np.diff(np.diff(losses) / width) < 0):
            chain.refuse(name, 'constant loss_knots must be convex in torque along each row')
    drives = (len(knots),)
    low, high = (chain.constant(name, key, constants[key], drives, env=nenv).astype(dtype)
                 for key in ('lower', 'upper'))
    chain.bracket(name, 'lower', low, 'upper', high, zero=True)
    chain.ordered(name, 'torque_knots[:, 0]', knots[:, 0], 'lower', low)
    chain.ordered(name, 'upper', high, 'torque_knots[:, -1]', knots[:, -1])
    for key in ('drive_efficiency', 'regen_efficiency'):
        chain.fraction(name, key, constants[key], drives, env=nenv)
    chain.constant(name, 'enabled', np.asarray(constants.get('enabled', True), dtype=bool), drives, env=nenv)


@functools.cache
def _kernel(nu, nknot):
    return ops.build('drive_loss_dispatch', nu=nu, nknot=nknot)


def _launch(device, load, velocity, torque_knots, loss_knots, drive_efficiency, regen_efficiency, lower, upper,
            enabled):
    """The kernel's outputs by output name, shaped as the reference's (``drive_torque`` (nenv, drives), the others
    (nenv,)): the tables and every drive parameter broadcast over the environments. Raises ``ValueError`` when the
    kernel marks an environment invalid."""
    nenv = len(load)
    drives, nknot = np.shape(torque_knots)
    outputs = ops.launch(
        _kernel(drives, nknot), device=device, load=load, velocity=velocity,
        torque_knots=np.broadcast_to(torque_knots, (nenv, drives, nknot)),
        loss_knots=np.broadcast_to(loss_knots, (nenv, drives, nknot)),
        **{name: np.broadcast_to(value, (nenv, drives)) for name, value in (
            ('drive_efficiency', drive_efficiency), ('regen_efficiency', regen_efficiency), ('lower', lower),
            ('upper', upper), ('enabled', enabled))})
    invalid = outputs.pop('invalid').reshape(nenv).astype(bool)
    if invalid.any():
        raise ValueError(f'drive_loss_dispatch: the kernel refused the inputs of environments '
                         f'{np.flatnonzero(invalid).tolist()} (non-finite values, a nonconvex or unordered loss '
                         'table, or limits and efficiencies out of range)')
    result = {}
    for name, value in outputs.items():
        value = value.reshape(nenv, -1).astype(load.dtype)
        result[name] = value if name == 'drive_torque' else value[:, 0]
    return result


def apply(m, d, ctrl, force, state, *, actuator, torque_knots, loss_knots, drive_efficiency, regen_efficiency,
          lower, upper, enabled=True, device='reference'):
    candidate = force['actuator_force']
    arguments = (np.ascontiguousarray(candidate[:, actuator]), np.ascontiguousarray(d.actuator_velocity[:, actuator]),
                 torque_knots, loss_knots, drive_efficiency, regen_efficiency, lower, upper,
                 np.asarray(enabled, dtype=bool))
    if device != 'reference':
        result = types.SimpleNamespace(**_launch(device, *arguments))
    else:
        result = ops.reference('drive_loss_dispatch')(*arguments)
    after = candidate.copy()
    after[:, actuator] = result.delivered
    return ({'actuator_force': after},
            {'motor_torque': result.drive_torque, 'loss': result.total_loss, 'unmet': result.unmet})
