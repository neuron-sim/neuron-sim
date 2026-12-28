"""tgs_stick in place of the friction update of the TGS sweeps: anchors that stick until the friction disk is cut.

The sweeps solve the contact normals; then, once per substep and contact in slot order, tgs_stick
integrates the tangential drift of the contact (by candidate id) and requests its cancellation within
the friction disk of the substep's normal impulse; tgs_apply_tangent applies the increment. The
anchors are the extra state ``tgs_stick_*`` (the operator's StickHistory), carried across substeps
and frames.

Both operators run on the Sim's device: on ``"cpu"`` their NumPy references, on ``"simulator"`` and
``"trainium"`` their kernels through ``ops.run`` (tgs_stick is a ``prepared`` operator: its ``bind`` packs one
substep and one slot per call, the adapter builds and launches the kernel).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _tgs

STATE = _tgs.STICK


def _stick(device, history, contact_id, valid, tangent, velocity, response, old_impulse, normal_impulse, friction,
           duration, kept):
    """``(impulse, delta, history)`` of one tgs_stick substep on ``(nenv, slot)`` rows, on ``device``."""
    if device == 'reference':
        result = ops.reference('tgs_stick')(contact_id, valid, tangent, velocity, response, old_impulse,
                                            normal_impulse, friction, duration, kept)
        return result.impulse, result.delta, result.history
    nenv, nslot = valid.shape
    step = (nenv, 1, nslot)
    # the kernel's bind takes [env, substep, slot, ...] and the snapshot [env, old slot, ...]
    snapshot = (kept.contact_id, kept.valid, kept.tangent, kept.offset)
    outputs = ops.run('tgs_stick', contact_id.reshape(step), valid.reshape(step), tangent.reshape(*step, 2, 3),
                      velocity.reshape(*step, 3), response.reshape(*step, 2, 2), old_impulse.reshape(*step, 2),
                      normal_impulse.reshape(step), friction.reshape(step), duration, snapshot, device=device)
    dtype = tangent.dtype
    impulse = outputs['impulse'][:, 0].astype(dtype)
    delta = outputs['delta'][:, 0].astype(dtype)
    cache = history(outputs['history_id'][:, 0].astype(contact_id.dtype), outputs['history_valid'][:, 0],
                    outputs['history_tangent'][:, 0].astype(dtype), outputs['history_offset'][:, 0].astype(dtype))
    return impulse, delta, cache


def step(state, args, *, device):
    """Tangential hook of the TGS solve: the tgs_contact_joint hook and ``done()`` with the anchors to keep.

    The history container is the reference's StickHistory (a named tuple, no computation); on a device its
    fields are the kernel's ``history_*`` outputs.
    """
    data = state.data
    contact_id = _tgs.contact_ids(state)
    history = ops.reference('tgs_stick', 'StickHistory')
    kept = [history(data.tgs_stick_contact_id, data.tgs_stick_valid, data.tgs_stick_tangent, data.tgs_stick_offset)]

    def tangential(linear, angular, xquat, arm, contacts, mass, inertia, frame, response, impulse, friction, valid,
                   duration):
        env = np.arange(len(valid))[:, None]
        parts = []
        for slot in range(valid.shape[1]):
            row = np.s_[:, slot:slot + 1]
            index = env, contacts[:, slot]
            velocity, spin = linear[index], angular[index]
            point = velocity + np.cross(spin, arm[:, slot])
            tangent = frame[row][..., 1:, :]
            total, delta, cache = _stick(
                device, history, contact_id[row], valid[row], tangent, (point[:, 1] - point[:, 0])[:, None],
                response[row], np.zeros_like(impulse[row][..., 1:]), impulse[row][..., 0], friction[row], duration,
                kept[0])
            # one slot per environment: (nenv, 1, ...) rows, as the kernel entry takes them
            moved, turned, _ = ops.run(
                'tgs_apply_tangent', velocity[:, None], spin[:, None], mass[row], inertia[row], arm[row], tangent,
                delta, valid[row], device=device)
            linear[index], angular[index] = moved[:, 0], turned[:, 0]
            impulse[:, slot, 1:] = total[:, 0]
            parts.append(cache)
        kept[0] = history(*(np.concatenate(field, axis=1) for field in zip(*parts, strict=True)))

    def done():
        values = dict(zip(('tgs_stick_contact_id', 'tgs_stick_valid', 'tgs_stick_tangent', 'tgs_stick_offset'),
                          kept[0], strict=True))
        return {name: np.asarray(value).astype(getattr(data, name).dtype) for name, value in values.items()}

    return tangential, done
