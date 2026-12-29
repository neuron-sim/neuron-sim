"""Drive law ``drive_calibration_map``: drive force and loss from a (speed, command) calibration map.

The working control is the command. Each actuator's force is the bilinear lookup of its map (constant
``map_id``, scalar or per actuator, into constants ``speed_axis`` (nmap, ns), ``command_axis`` (nmap, nc),
``torque`` and ``loss`` (nmap, ns, nc)) at its actuator velocity and command; optional ``valid`` (per
actuator or per environment and actuator) leaves the others at zero. Activation advances as the model
defines (``act_dot`` of the standard ``actuation`` operator on the same control). State ``loss`` (power).
The looked-up force goes through the standard transmission with the moment rows of channels that are
not valid at zero, as the operator masks them: the actuators' ``forcerange``, the tendon and joint
``actfrcrange`` and gravity compensation apply, as for ordinary actuation. Channels that are not valid
keep force zero; ``loss`` is the map's value at the looked-up point. ``transmit`` sends a force an
insert returns through the same transmission, without ``forcerange``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain

STAGE = 'law'
READS = ('qvel',)
WRITES = ('act_dot', 'actuator_force', 'qfrc_actuator')
CONSTANTS = ('map_id', 'speed_axis', 'command_axis', 'torque', 'loss')
OPTIONAL = ('valid',)


def state(constants):
    return (('loss', ('nu',), 'real'),)


def check(model, constants, nenv=None):
    name = 'drive_calibration_map'
    chain.standard_actuators(model, name)
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses them too):
    # tables of maps (nmap, ns, nc) with at least two knots per axis, finite strictly increasing axes, samples
    # not infinite (NaN marks a missing one) and losses nonnegative; map_id an integer naming a map where valid
    speed_axis, command_axis = (chain.values(name, key, constants[key]) for key in ('speed_axis', 'command_axis'))
    tables = []
    for key in ('torque', 'loss'):
        try:
            tables.append(np.asarray(constants[key], dtype=np.float64))
        except (TypeError, ValueError):
            chain.refuse(name, f'constant {key} must be a float array, got {constants[key]!r}')
    torque, loss = tables
    if (torque.ndim != 3 or not torque.shape[0] or min(torque.shape[1:]) < 2 or loss.shape != torque.shape
            or speed_axis.shape != torque.shape[:2] or command_axis.shape != torque.shape[::2]):
        chain.refuse(name, 'needs torque and loss as (nmap, ns, nc) maps with speed_axis (nmap, ns) and command_axis '
                           f'(nmap, nc), at least one map and two knots per axis, got shapes {torque.shape}, '
                           f'{loss.shape}, {speed_axis.shape}, {command_axis.shape}')
    for key, axis in (('speed_axis', speed_axis), ('command_axis', command_axis)):
        chain.increasing(name, key, axis)
    for key, table in (('torque', torque), ('loss', loss)):
        with np.errstate(over='ignore'):
            if np.isinf(table.astype(np.float32)).any():
                chain.refuse(name, f'constant {key} must not be infinite in float32 (NaN marks a missing sample)')
    if np.any(loss < 0):
        chain.refuse(name, f'constant loss must be nonnegative, got {loss[loss < 0].flat[0]!r}')
    map_id = chain.integer(name, 'map_id', constants['map_id'], (model.nu,), env=nenv)
    valid = np.asarray(constants.get('valid', True), dtype=bool)
    chain.constant(name, 'valid', valid, (model.nu,), env=nenv)
    try:
        map_id, valid = np.broadcast_arrays(map_id, valid)
    except ValueError:
        chain.refuse(name, 'constants map_id and valid do not broadcast together (environment axes of different '
                           'lengths)')
    outside = valid & ((map_id < 0) | (map_id >= len(torque)))
    if np.any(outside):
        chain.refuse(name, f'constant map_id must name a map (0 .. {len(torque) - 1}) where valid, got '
                           f'{map_id[outside].flat[0]!r}')


def apply(m, d, ctrl, force, state, *, map_id, speed_axis, command_axis, torque, loss, valid=True, device='reference'):
    dtype = ctrl.dtype
    tables = (np.asarray(value, dtype=dtype) for value in (speed_axis, command_axis, torque, loss))
    result = ops.run('drive_calibration_map', d.actuator_moment, d.qvel, ctrl, np.asarray(map_id), *tables,
                     valid=np.asarray(valid, dtype=bool), device=device)
    dynamics = chain.actuation_segment(m, d.replace(ctrl=ctrl), device=device)
    committed, load = chain.actuation_transmit(m, d, result.actuator_force, chain.masked_moment(d, valid),
                                           forcerange=True, device=device)
    committed = np.where(chain.channel_mask(d, valid), committed, 0)
    return ({'act_dot': dynamics.act_dot, 'actuator_force': committed, 'qfrc_actuator': load},
            {'loss': result.loss_power})


def transmit(m, d, force, *, valid=True, device='reference', **constants):
    """The standard transmission of a force an insert returns; channels that are not valid add no joint load."""
    return chain.actuation_transmit(m, d, force, chain.masked_moment(d, valid), device=device)
