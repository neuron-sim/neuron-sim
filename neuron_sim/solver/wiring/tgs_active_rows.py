"""tgs_active_rows in place of the joint and contact sweeps of the TGS solve: normal rows that close only.

Each normal row is solved at a visit only if the separation predicted without its own response would
close within the substep; there is no friction and no restitution. With ``tgs_warmstart`` the first
substep starts from the normal impulses tgs_frame_warmstart carries from the previous frame (already
in the velocities, as the operator's ``old_impulse``), and the frame's net normal impulses are saved.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _tgs


def check(model):
    """Refuse models with slide-limit rows."""
    _tgs.contact_only(model, "tgs_contact='active_rows'")


def step(state, args, seed, *, device):
    """Contact hook of the TGS solve: the operator's trace and the warm-start history to keep; it runs on
    ``device``."""
    linear, angular = args['linear'].copy(), args['angular'].copy()
    old, done = 0, None
    if seed is not None:
        start, done = seed(state, args)
        _, arm = _tgs.pairs(args)
        old = start(linear, angular, arm)[..., 0]
    trace = ops.run(
        'tgs_active_rows', args['xpos'], args['xquat'], linear, angular, args['inv_mass'], args['inv_inertia'], args['body'],
        args['anchor'], args['frame'][..., 0, :], args['gap0'], args['valid'], args['timestep'], args['substeps'],
        args['iterations'], old_impulse=old, device=device)
    if done is None:
        return trace, {}
    total = np.zeros((*args['valid'].shape, 3), dtype=args['xpos'].dtype)
    total[..., 0] = trace.impulse.sum(axis=2)
    return trace, done(total)
