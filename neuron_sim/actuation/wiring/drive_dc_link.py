"""Force-stage member ``drive_dc_link``: DC link capacitors that ration motor current on a shortage.

Constant ``group_id`` (nu,) connects each actuator's drive to a link capacitor (-1: not connected; such
actuators keep their force); the link count is ``max(group_id) + 1``. The motor current of each
connected actuator is its law force over ``torque_constant`` in magnitude (zero where the constant is
zero): drive current where the force and the actuator velocity of the step do not oppose, regeneration
current where they do. Input ``drive_dc_link_supply_current`` (A per actuator, nonnegative;
``Options(initial=...)`` and ``Solver.write``) charges the link. A link that runs out of charge shares it
among its drives in proportion; the force of a rationed drive becomes ``|torque_constant|`` times its
delivered current, with the sign of the law force. Surplus at ``voltage_limit`` goes to the shunt. State
``drive_dc_link_sag`` (per link, ``voltage_limit`` minus the link voltage; zero: charged to the limit) is
fed back on the next step; ``_drive_current``, ``_regen_current`` and ``_shunt_current`` report the step.
Optional ``connected`` is a scalar or one flag per actuator; a drive that is not connected keeps its force.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import parameters, timestep

STAGE = 'force'
READS = ()
CONSTANTS = ('group_id', 'capacitance', 'voltage_limit', 'torque_constant')
OPTIONAL = ('connected',)
INPUTS = ('supply_current',)


def _links(constants):
    return int(np.max(constants['group_id'])) + 1


def state(constants):
    links = _links(constants)
    return (('supply_current', ('nu',), 'real'), ('sag', (links,), 'real'), ('drive_current', ('nu',), 'real'),
            ('regen_current', ('nu',), 'real'), ('shunt_current', (links,), 'real'))


def check(model, constants, nenv=None):
    from neuron_sim.errors import OptionsError

    group = np.asarray(constants['group_id'])
    if group.shape != (model.nu,) or group.dtype.kind not in 'iu' or np.any(group < -1) or np.all(group < 0):
        raise OptionsError('actuation Options.inserts: drive_dc_link needs group_id as nu link indices or -1, at '
                           'least one link')
    # what the reference refuses at the step, refused here for every device (the kernel does not check the values;
    # it and the insert refuse the shapes too): capacitance positive, per link or per environment; voltage_limit
    # nonnegative, per link, and torque_constant not NaN, per actuator (the insert broadcasts them without an
    # environment axis); connected per actuator or per environment
    name, links = 'drive_dc_link', (int(group.max()) + 1,)
    chain.constant(name, 'capacitance', constants['capacitance'], links, positive=True, env=nenv)
    chain.constant(name, 'voltage_limit', constants['voltage_limit'], links, nonnegative=True, env=False)
    chain.constant(name, 'torque_constant', constants['torque_constant'], (model.nu,), infinite=('+', '-'), env=False)
    chain.constant(name, 'connected', np.asarray(constants.get('connected', True), dtype=bool), (model.nu,), env=nenv)


def _refuse(voltage, limit, group_id, connected, currents):
    """Refuse on every device the batch the operator's NumPy reference refuses for its values
    (``drives/drive_dc_link/reference.py``: a NaN, an Inf or a negative current on a connected channel with a link,
    a link voltage outside ``[0, voltage_limit]``), with the reference's ValueError.

    The kernel does not check its inputs: it gave a link whose current is NaN a full charge (sag 0) and the drive a
    NaN force, where the reference refuses the batch and the chain keeps the diverged environment to itself (its
    standard actuation, its state as it was). With the same refusal on the simulator and on trainium the chain does
    the same there, so each environment gets the same result on every device; the kernel computes each environment
    on its own, so the other environments are those of a run without the bad one on every device.
    """
    group_id = np.asarray(group_id)
    active = np.broadcast_to(np.asarray(connected, dtype=bool), currents[0].shape) & (group_id >= 0)
    for current in currents:
        current = np.where(active, current, 0)
        if not np.all(np.isfinite(current) & (current >= 0)):
            raise ValueError('expected finite nonnegative active currents')
    if not np.all(np.isfinite(limit) & (voltage >= 0) & (voltage <= limit)):
        raise ValueError('voltage outside finite link limits')


def apply(m, d, ctrl, force, state, *, group_id, capacitance, voltage_limit, torque_constant, connected=True,
          device='reference'):
    candidate = force['actuator_force']
    dtype, nu = candidate.dtype, candidate.shape[1]
    group_id = np.asarray(group_id)
    (constant,) = parameters(dtype, (nu,), torque_constant)
    (limit,) = parameters(dtype, (_links({'group_id': group_id}),), voltage_limit)
    current = np.abs(np.divide(candidate, constant, out=np.zeros_like(candidate), where=constant != 0))
    regen = candidate * d.actuator_velocity < 0
    drive = np.where(regen, 0, current).astype(dtype)
    voltage, regen_current = limit - state['sag'], np.where(regen, current, 0).astype(dtype)
    if device != 'reference':
        _refuse(voltage, limit, group_id, connected, (state['supply_current'], drive, regen_current))
    result = ops.run('drive_dc_link', voltage, capacitance, limit, group_id, state['supply_current'],
                     drive, regen_current, timestep(m, dtype), connected=np.asarray(connected, dtype=bool),
                     device=device)
    active = np.asarray(connected, dtype=bool) & (group_id >= 0)
    rationed = active & (result.drive_current != drive)
    after = np.where(rationed, np.sign(candidate) * np.abs(constant) * result.drive_current, candidate)
    return ({'actuator_force': after},
            {'sag': limit - result.voltage, 'drive_current': result.drive_current,
             'regen_current': result.regen_current, 'shunt_current': result.shunt_current})
