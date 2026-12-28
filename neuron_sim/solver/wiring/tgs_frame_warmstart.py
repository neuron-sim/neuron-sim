"""tgs_frame_warmstart in place of the cold start of the TGS solve's first substep.

At the entry of the first substep each contact that persists under the same candidate id, body pair
and anchors (within ``tgs_anchor_tol``) starts from the frame impulse it had last frame, projected
onto its new frame and friction disk and already applied to the velocities; after the solve the
frame's net impulses are saved. The history is the extra state ``tgs_frame_*`` (the operator's
FrameHistory). With ``tgs_friction`` or ``tgs_contact='active_rows'`` only the normal impulses are
carried.
"""

from functools import partial

from neuron_sim import ops
from neuron_sim.solver.wiring import _tgs

STATE = _tgs.FRAME


def step(state, args, *, device, anchor_tol=0.0, normal_only=False):
    """Seed hook of the TGS solve: the tgs_contact_joint seed and ``done(total)`` that saves the history.

    The warm start and the history save (the operator's ``save_frame_history`` entry) run on ``device``.
    """
    data = state.data
    contact_id = _tgs.contact_ids(state)
    body, anchor, frame, valid = args['body'], args['anchor'], args['frame'], args['valid']
    friction = 0 if normal_only else args['friction']
    history = _tgs.frame_history(data, state.dt)
    warmstart = partial(ops.run, 'tgs_frame_warmstart', device=device)

    def seed(linear, angular, arm):
        result = warmstart(contact_id, body, anchor, valid, frame, friction, arm, linear, angular, args['inv_mass'],
                           args['inv_inertia'], state.dt, 0, history, anchor_tol=anchor_tol)
        linear[...], angular[...] = result.linear, result.angular
        return result.impulse

    def done(total):
        save = ops.entry('tgs_frame_warmstart', 'save_frame_history', 'save_frame_history')
        return _tgs.frame_fields(data, save(contact_id, body, anchor, valid, frame, total, state.dt, device=device))

    return seed, done
