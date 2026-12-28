"""tgs_frame_transport in place of the friction update of the TGS sweeps: tangent frames carried with the normal.

The sweeps solve the contact normals; then, once per substep and contact in slot order, the contact's
tangent frame, friction impulse and stick offset are carried from the previous substep (or frame)
along the rotation of its normal, and the stick offset is cancelled within the friction disk of the
substep's normal impulse. A slot's history is kept while the slot holds the same candidate id; it is
the extra state ``tgs_transport_*`` (the operator's FrameHistory, world vectors, and the slot's id).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _tgs

STATE = _tgs.TRANSPORT


def step(state, args, *, device):
    """Tangential hook of the TGS solve: the tgs_contact_joint hook and ``done()`` with the history to keep.

    The operator runs on ``device``; its history is the reference's FrameHistory container, whose fields the
    kernel entry reads by name.
    """
    data = state.data
    contact_id = _tgs.contact_ids(state)
    history = ops.reference('tgs_frame_transport', 'FrameHistory')
    same = data.tgs_transport_valid & (data.tgs_transport_contact_id == contact_id)
    kept = [history(same, data.tgs_transport_frame, data.tgs_transport_impulse, data.tgs_transport_offset)]
    anchor = args['anchor']

    def tangential(linear, angular, xquat, arm, contacts, mass, inertia, frame, response, impulse, friction, valid,
                   duration):
        env = np.arange(len(valid))[:, None]
        parts = []
        for slot in range(valid.shape[1]):
            row = np.s_[:, slot:slot + 1]
            index = env, contacts[:, slot]
            result = ops.run('tgs_frame_transport', frame[row][..., 0, :], anchor[row], xquat[index][:, None],
                             linear[index][:, None], angular[index][:, None], mass[row], inertia[row],
                             impulse[row][..., 0], friction[row], duration, valid[row],
                             history(*(field[row] for field in kept[0])), device=device)
            linear[index], angular[index] = result.linear[:, 0], result.angular[:, 0]
            impulse[:, slot, 1:] = np.einsum('eij,ej->ei', frame[:, slot, 1:], result.history.impulse[:, 0])
            parts.append(result.history)
        kept[0] = history(*(np.concatenate(field, axis=1) for field in zip(*parts, strict=True)))

    def done():
        cache = kept[0]
        values = dict(tgs_transport_contact_id=np.where(cache.valid, contact_id, -1), tgs_transport_valid=cache.valid,
                      tgs_transport_frame=cache.frame, tgs_transport_impulse=cache.impulse,
                      tgs_transport_offset=cache.offset)
        return {name: np.asarray(value).astype(getattr(data, name).dtype) for name, value in values.items()}

    return tangential, done
