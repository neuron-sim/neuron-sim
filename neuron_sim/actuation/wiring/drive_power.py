"""Force-stage member ``drive_power``: group drive and regeneration power budgets at the current qvel.

Actuators that ``group_slots`` does not list keep their force. State ``drive_power_drive_used`` and
``drive_power_regen_used`` hold each group's power use in the last step. On the simulator the step runs
the operator's kernel (built per actuator and degree-of-freedom count and group layout).
"""

import functools

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('group_slots', 'drive_budget', 'regen_budget')


def state(constants):
    groups = len(np.asarray(constants['group_slots']))
    return (('drive_used', (groups,), 'real'), ('regen_used', (groups,), 'real'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, before its state is sized:
    ``group_slots`` a (groups, slots) integer matrix of actuator indices or -1, each actuator at most once;
    ``drive_budget`` and ``regen_budget`` nonnegative (+inf allowed), scalar, per group or per environment."""
    slots = chain.group_slots('drive_power', constants['group_slots'], model.nu)
    for key in ('drive_budget', 'regen_budget'):
        chain.constant('drive_power', key, constants[key], (len(slots),), nonnegative=True, infinite='+', env=nenv)


@functools.cache
def _kernel(nu, nv, slots):
    from neuron_sim.actuation.drives.drive_power import kernel

    return kernel.build(nu=nu, nv=nv, group_slots=np.array(slots))


def _launch(device, moment, qvel, candidate, slots, drive_budget, regen_budget):
    """The operator's kernel on ``device``: ``(actuator_force, drive_used, regen_used)``."""
    nenv, nu, nv = moment.shape
    groups = (nenv, len(slots))
    result = ops.launch(_kernel(nu, nv, tuple(map(tuple, slots.tolist()))), device=device, actuator_moment=moment,
                        qvel=qvel, candidate_force=candidate,
                        drive_budget=np.broadcast_to(np.asarray(drive_budget, candidate.dtype), groups),
                        regen_budget=np.broadcast_to(np.asarray(regen_budget, candidate.dtype), groups),
                        enabled=np.ones((nenv, nu), np.int32))
    return tuple(result[name].reshape(shape).astype(candidate.dtype)
                 for name, shape in (('actuator_force', (nenv, nu)), ('drive_used', groups), ('regen_used', groups)))


def apply(m, d, ctrl, force, state, *, group_slots, drive_budget, regen_budget, device='reference'):
    candidate = force['actuator_force']
    slots = np.asarray(group_slots)
    listed = np.zeros(candidate.shape[1], dtype=bool)
    listed[slots[slots >= 0]] = True
    if device != 'reference':
        actuator_force, drive_used, regen_used = _launch(device, d.actuator_moment, d.qvel, candidate, slots,
                                                         drive_budget, regen_budget)
        return ({'actuator_force': np.where(listed, actuator_force, candidate)},
                {'drive_used': drive_used, 'regen_used': regen_used})
    result = ops.reference('drive_power')(d.actuator_moment, d.qvel, candidate, slots, drive_budget, regen_budget)
    return ({'actuator_force': np.where(listed, result.actuator_force, candidate)},
            {'drive_used': result.drive_used, 'regen_used': result.regen_used})
