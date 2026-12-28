"""noslip_anchor_history in place of noslip_step: NoSlip that also cancels drift at persistent contact anchors.

After the Newton solve, the bodies' post-solve velocities and contact frames come from
``IterativeStepState.rigid``. A contact keeps a body-local anchor on each of its two bodies (in the
frame of the body's inertia axes, ``ximat``) for as long as it persists under the same candidate id
and body pair; the correction drives the tangential drift between the two anchors to zero within one
step, inside what is left of the friction disk (first sliding coefficient). The anchors are the
extra state ``noslip_anchor_contact_id``, ``noslip_anchor_body_id``, ``noslip_anchor_valid`` and
``noslip_anchor_local`` (the operator's AnchorHistory), carried from frame to frame.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.solver.wiring import _noslip, _pgs

READS = _noslip.READS
STATE = (
    FieldSpec('noslip_anchor_contact_id', (_pgs.contacts,), 'int', 'solve', 'noslip_anchor_contact_id'),
    FieldSpec('noslip_anchor_body_id', (_pgs.contacts, 2), 'int', 'solve', 'noslip_anchor_body_id'),
    FieldSpec('noslip_anchor_valid', (_pgs.contacts,), 'bool', 'solve', 'noslip_anchor_valid'),
    FieldSpec('noslip_anchor_local', (_pgs.contacts, 2, 3), 'real', 'solve', 'noslip_anchor_local'),
)


def step(model, data, *, device):
    """Correction hook of the NoSlip schedule: the fields it changes after the Newton solve, anchors included.

    The correction runs on ``device`` (the Sim's: its NumPy reference on ``"cpu"``, its kernel on
    ``"simulator"``); the anchors are passed in the AnchorHistory of the role that runs.
    """
    state, args, linear, angular, load, valid = _noslip.solved(model, data)
    role = 'reference' if device == 'reference' else 'kernel'
    history = ops.locate('noslip_anchor_history', role).AnchorHistory(
        data.noslip_anchor_contact_id, data.noslip_anchor_body_id, data.noslip_anchor_valid, data.noslip_anchor_local)
    result = ops.run(
        'noslip_anchor_history', args['contact_id'], args['body_id'], valid, data.contact_pos, args['frame'], data.xipos, data.ximat,
        args['cvel'], args['inv_mass'], args['inv_inertia'], np.where(valid, load[..., 0], 0),
        np.where(valid, data.contact_friction[..., 0], 0), np.where(valid[..., None], load[..., 1:3], 0), state.dt,
        int(model.opt.noslip_iterations), history, device=device)
    force = _noslip.world(args['frame'], result.impulse)
    updates = _noslip.commit(state, data, _noslip.generalized(args, linear, angular, force), result.impulse)
    kept = result.history
    updates.update(noslip_anchor_contact_id=kept.contact_id.astype(data.noslip_anchor_contact_id.dtype),
                   noslip_anchor_body_id=kept.body_id.astype(data.noslip_anchor_body_id.dtype),
                   noslip_anchor_valid=kept.valid.astype(bool),
                   noslip_anchor_local=kept.anchor.astype(data.noslip_anchor_local.dtype))
    return updates
