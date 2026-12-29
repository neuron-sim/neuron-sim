"""Force-stage member ``power_group_batch``: DC supply groups with histories kept by group identity.

Constant ``group_id`` (groups,) gives each supply group an integer identity (-1 pads), the same in every
environment; ``actuator_group`` (nu,) connects each actuator to a group identity (-1: not connected; such
actuators keep their force). Each supply (``open_voltage``, ``resistance``, storage ``capacity`` in joules)
meets the electrical power of its drives at the step's speed (``drive_efficiency``, ``regen_efficiency``)
within ``drive_budget`` and ``regen_budget``; the rationed forces replace the law forces. State
``power_group_batch_energy``, ``_bus_voltage`` and ``_current`` (per group) are the history fed back on the
next step; ``_primed`` is false until an environment's first step, which starts from ``initial_energy`` and
open circuit (``Solver.reset`` clears it). ``_draw``, ``_regen``, ``_unmet`` and ``_rejected`` (per group,
joules) report the step. Optional ``enabled`` is a scalar or one flag per actuator.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('group_id', 'actuator_group', 'initial_energy', 'capacity', 'open_voltage', 'resistance',
             'drive_budget', 'regen_budget')
OPTIONAL = ('drive_efficiency', 'regen_efficiency', 'enabled')


def state(constants):
    groups = len(np.asarray(constants['group_id']))
    return (('primed', (1,), 'bool'), ('energy', (groups,), 'real'), ('bus_voltage', (groups,), 'real'),
            ('current', (groups,), 'real'), ('draw', (groups,), 'real'), ('regen', (groups,), 'real'),
            ('unmet', (groups,), 'real'), ('rejected', (groups,), 'real'))


def _supply(name, key, value, live, nenv, *, positive=False):
    """Supply constant ``key``: scalar, per group or with an environment axis, finite and nonnegative (``positive``:
    above zero) in float32 on the groups ``live`` marks; the reference pads the others before it checks them."""
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        chain.refuse(name, f'constant {key} must be a float or float array, got {value!r}')
    chain.constant(name, key, np.zeros(array.shape), live.shape, env=nenv)  # its shape only
    return chain.values(name, key, np.where(live, array, 1), nonnegative=True, positive=positive)


def check(model, constants, nenv=None, dtype=None):
    from neuron_sim.errors import OptionsError

    group = np.asarray(constants['group_id'])
    owner = np.asarray(constants['actuator_group'])
    live = group[group >= 0]
    if (group.ndim != 1 or group.dtype.kind not in 'iu' or np.any(group < -1)
            or np.unique(live).size != live.size or owner.shape != (model.nu,) or owner.dtype.kind not in 'iu'
            or not np.all((owner == -1) | np.isin(owner, live))):
        raise OptionsError('actuation Options.inserts: power_group_batch needs group_id as unique group identities or '
                           '-1, and '
                           'actuator_group as nu of those identities or -1')
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses them too)
    name, live = 'power_group_batch', group >= 0
    supply = {key: _supply(name, key, constants[key], live, nenv, positive=key == 'open_voltage')
              for key in CONSTANTS[2:]}
    precision = np.float32 if dtype is None else dtype
    chain.ordered(name, 'initial_energy', supply['initial_energy'].astype(precision), 'capacity',
                  supply['capacity'].astype(precision))
    for key in ('drive_efficiency', 'regen_efficiency'):
        chain.fraction(name, key, constants.get(key, 1), (model.nu,), env=nenv)
    enabled = np.shape(constants.get('enabled', True))
    chain.constant(name, 'enabled', np.zeros(enabled), (model.nu,), env=nenv)  # its shape only


def apply(m, d, ctrl, force, state, *, group_id, actuator_group, initial_energy, capacity, open_voltage,
          resistance, drive_budget, regen_budget, drive_efficiency=1, regen_efficiency=1, enabled=True,
          device='reference'):
    candidate = force['actuator_force']
    nenv = len(candidate)
    groups = np.broadcast_to(np.asarray(group_id), (nenv, len(group_id)))
    owners = np.broadcast_to(np.asarray(actuator_group), candidate.shape)
    previous = ops.reference('power_group_batch', 'PowerGroupState')(
        groups, state['energy'], state['bus_voltage'], state['current'])
    result = ops.run(
        'power_group_batch', d.actuator_moment, d.qvel, candidate, groups, owners, initial_energy, capacity,
        timestep(m, candidate.dtype), open_voltage, resistance, drive_budget, regen_budget, drive_efficiency,
        regen_efficiency, np.asarray(enabled, dtype=bool), previous=previous, reset=~state['primed'][:, 0],
        device=device)
    connected = np.asarray(actuator_group) >= 0
    return ({'actuator_force': np.where(connected, result.bus.actuator_force, candidate)},
            {'primed': np.ones((nenv, 1), dtype=bool), 'energy': result.state.energy,
             'bus_voltage': result.state.bus_voltage, 'current': result.state.current, 'draw': result.draw,
             'regen': result.regen, 'unmet': result.unmet, 'rejected': result.rejected})
