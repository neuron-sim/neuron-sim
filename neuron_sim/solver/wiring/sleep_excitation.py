"""sleep_excitation in place of the force wake test of the sleep advance (any nonzero xfrc_applied).

With ``Sleep(wake="excitation", excitation=SleepExcitation(...))`` an applied wrench wakes a sleeping
island only when sleep_excitation finds the island's load (the summed norms of the velocity changes
the wrenches would cause in one step) at or above ``single_limit``, or that load plus ``decay`` times
the island's remembered load at or above ``accumulated_limit``. The islands are those of the last
frame (``body_island``); the wrench acts at the COM (xfrc_applied is force and COM torque). A wrench
on an awake body is applied by the advance as before; one that does not wake its island is dropped
with the frame's events. Extra state: ``sleep_activity_members`` and ``sleep_activity_load``, the
operator's History (cleared for reset environments).

The operator runs on the Sim's device: on ``"cpu"`` its NumPy reference, on ``"simulator"`` its kernel,
built once per body count and launched port by port (a cleared history is passed as zeroed old ports).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.solver.wiring import _kernel_ports


def fields(nbody):
    """The extra state of ``nbody`` sleep bodies: the island membership and load remembered."""
    return (FieldSpec('sleep_activity_members', (nbody, nbody), 'bool', 'sleep_step', 'sleep_activity_members'),
            FieldSpec('sleep_activity_load', (nbody,), 'real', 'sleep_step', 'sleep_activity_load'))


def excitation_on(device, members, asleep, fixed, xpos, point, xfrc_applied, inv_mass, inv_inertia, dt, *, decay,
                  single_limit, accumulated_limit, history):
    """sleep_excitation on ``device``: the NumPy reference on ``'reference'``, else its kernel launched port by
    port; ``(wake, members, activity)`` of the result either way (bool, bool, the dtype of ``xpos``)."""
    if device == 'reference':
        result = ops.reference('sleep_excitation')(
            members, asleep, fixed, xpos, point, xfrc_applied, inv_mass, inv_inertia, dt, decay=decay,
            single_limit=single_limit, accumulated_limit=accumulated_limit, history=history)
        return result.wake, result.history.members, result.history.activity
    nenv, nisland, nbody = members.shape
    scalars = {name: np.full(nenv, value, xpos.dtype) for name, value in (
        ('dt', dt), ('decay', decay), ('single_limit', single_limit), ('accumulated_limit', accumulated_limit))}
    tiles = _kernel_ports.tiles(
        'sleep_excitation', {'nbody': nbody, 'nisland': nisland}, device, members=members, asleep=asleep,
        fixed=fixed, xpos=xpos, point=point, xfrc_applied=xfrc_applied, inv_mass=inv_mass,
        inv_inertia=inv_inertia, old_members=history.members, old_activity=history.activity, **scalars)
    return (tiles['wake'].reshape(nenv, nbody).astype(bool),
            tiles['history_members'].reshape(nenv, nisland, nbody).astype(bool),
            tiles['activity'].reshape(nenv, nisland).astype(xpos.dtype))


def step(data, velocity, live, dt, *, decay, single_limit, accumulated_limit, device):
    """Wake hook of the sleep step: the bodies woken and the history to keep."""
    nbody = data.body_island.shape[1]
    members = data.body_island[:, None, :] == np.arange(nbody)[None, :, None]
    fresh = data.reset[:, None]
    history = ops.reference('sleep_excitation', 'History')(
        np.where(fresh[..., None], False, data.activity_members), np.where(fresh, 0, data.activity_load))
    wake, kept_members, activity = excitation_on(
        device, members, data.sleeping, data.fixed | ~live[:, None], data.xpos, data.xpos, data.xfrc_applied,
        data.inv_mass, data.inv_inertia, dt, decay=decay, single_limit=single_limit,
        accumulated_limit=accumulated_limit, history=history)
    kept = dict(activity_members=kept_members, activity_load=activity.astype(data.activity_load.dtype))
    return wake, kept
