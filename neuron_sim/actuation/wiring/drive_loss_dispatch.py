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

STAGE = 'force'
READS = ()
CONSTANTS = ('actuator', 'torque_knots', 'loss_knots', 'drive_efficiency', 'regen_efficiency', 'lower', 'upper')
OPTIONAL = ('enabled',)


def state(constants):
    return (('motor_torque', (len(np.asarray(constants['torque_knots'])),), 'real'),
            ('loss', (1,), 'real'), ('unmet', (1,), 'real'))


def check(model, constants):
    from neuron_sim.errors import OptionsError

    actuator = constants['actuator']
    if not isinstance(actuator, (int, np.integer)) or isinstance(actuator, bool) or not 0 <= actuator < model.nu:
        raise OptionsError('actuation Options.inserts: drive_loss_dispatch needs actuator, the index of the shaft '
                           'actuator')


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
