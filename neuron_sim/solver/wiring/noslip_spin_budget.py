"""noslip_spin_budget in place of noslip_step: body-space correction of two tangents and the normal spin.

After the Newton solve, the bodies' post-solve velocities, inverse masses and contact frames come from
``IterativeStepState.rigid`` (as in the PGS contact solve). Each contact with tangent rows gets the
coefficients (first and second sliding, torsional; torsional only with condim 4 or more) and the
tangential and spin impulses of the solve; the correction shares what is left of the friction budget.
Its impulses go back to the generalized coordinates through the bodies' COM Jacobians.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _noslip

READS = _noslip.READS


def step(model, data, *, device):
    """Correction hook of the NoSlip schedule: the fields it changes after the Newton solve; the correction runs
    on ``device`` (the Sim's: its NumPy reference on ``"cpu"``, its kernel on ``"simulator"``)."""
    state, args, linear, angular, load, valid = _noslip.solved(model, data)
    dim = data.contact_dim
    friction = np.where(valid[..., None], data.contact_friction[..., :3], 0)
    friction[..., 2] = np.where(dim >= 4, friction[..., 2], 0)
    main = np.where(friction > 0, load[..., 1:4], 0)
    impulse, _, _ = ops.run(
        'noslip_spin_budget', args['cvel'], args['inv_mass'], args['inv_inertia'], args['body_id'], args['frame'], args['arm'],
        np.where(valid, load[..., 0], 0), friction, main, valid, int(model.opt.noslip_iterations), device=device)
    force = _noslip.world(args['frame'], impulse)
    torque = impulse[..., 2, None] * args['frame'][..., 0, :]
    return _noslip.commit(state, data, _noslip.generalized(args, linear, angular, force, torque), impulse)
