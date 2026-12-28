"""tgs_history_timestep in place of the joint and contact sweeps of the TGS solve: contacts warm started by interval.

The substeps have equal durations. A contact that persists under the same candidate id, body pair
and anchors (within ``tgs_anchor_tol``) starts from the impulse rate it kept over the time it was
covered last frame; the history is the extra state ``tgs_frame_*`` (the operator's FrameHistory,
``tgs_frame_timestep`` holding the covered time per slot). Friction is solved, restitution is not.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _tgs

STATE = _tgs.FRAME


def check(model):
    """Refuse models with slide-limit rows."""
    _tgs.contact_only(model, "tgs_contact='history_timestep'")


def step(state, args, seed, *, device, anchor_tol=0.0):
    """Contact hook of the TGS solve: the operator's trace and the history to keep; it runs on ``device``."""
    data, valid = state.data, args['valid']
    dtype, steps = args['xpos'].dtype, args['substeps']
    duration = np.full((len(valid), steps), state.dt / dtype.type(steps), dtype=dtype)
    trace = ops.run(
        'tgs_history_timestep', args['xpos'], args['xquat'], args['linear'], args['angular'], args['inv_mass'], args['inv_inertia'],
        np.zeros_like(args['xpos']), _tgs.contact_ids(state), args['body'], args['anchor'], args['frame'],
        args['gap0'], args['friction'], np.broadcast_to(valid[..., None], (*valid.shape, steps)).copy(), duration,
        args['iterations'], _tgs.frame_history(data), anchor_tol=anchor_tol, device=device)
    return trace, _tgs.frame_fields(data, trace.history)
