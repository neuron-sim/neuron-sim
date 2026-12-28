"""tgs_rotational_friction inserted into the TGS solve: twist and rolling friction at the contacts.

With ``Options(method="tgs", rotational_friction=True)``, once per substep after the joint and contact
sweeps (and after the friction hook of ``tgs_friction``), tgs_rotational_friction advances the body
spins over one substep of the solve's duration with the solve's iteration count. Each contact's
torque impulse about its normal (twist) and its two tangents (rolling) is bounded by its
coefficients, ``contact_friction[2:5]`` of contacts with condim 4 (twist) or 6 (twist and rolling),
times the normal impulse the sweeps gave the contact in this substep. The operator takes inverse
inertias in body axes and rotates them with its attitudes; the TGS sweeps keep the world inverse
inertias of the step's entry, so the operator is given those with identity attitudes, and its
attitudes are not used (the solve integrates the poses).
"""

import numpy as np

from neuron_sim import ops


def step(state, args, *, device):
    """Insert of the TGS solve: the tgs_contact_joint exit insert and ``done()`` (no state); the operator runs on
    ``device``."""
    friction = state.rigid(args['iterations'])['friction'][..., 1:]
    valid = args['valid']
    body = np.where(valid[..., None], args['body'], 0)
    frame = args['frame'][:, :, None]
    inertia = args['inv_inertia']

    def insert(linear, angular, position, xquat, impulse, duration):
        identity = np.zeros((*angular.shape[:2], 4), angular.dtype)
        identity[..., 0] = 1
        trace = ops.run('tgs_rotational_friction', identity, angular.copy(), inertia, body, frame,
                        impulse[:, :, None, 0].copy(), friction, valid, duration, args['iterations'], device=device)
        angular[...] = trace.angular[:, :, -1]

    return 'exit', insert, dict
