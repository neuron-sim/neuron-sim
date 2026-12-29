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


def check(model, constants):
    chain.standard_actuators(model, 'drive_calibration_map')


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
