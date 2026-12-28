"""noslip_patch_motion in place of noslip_step: one rigid-slip correction per contact patch.

After the Newton solve, a patch is the set of contacts of one geom pair (with tangent rows and a
positive normal impulse). Each patch removes its load-weighted tangential slip and spin about the
normal, within mu times its total normal impulse less the friction the solve already spent there
(the L2 norm of the solve's tangential impulses of the patch). Velocities, inverse masses and frames
come from ``IterativeStepState.rigid``; the impulses go back through the bodies' COM Jacobians.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _noslip, _pgs

READS = _noslip.READS


def _spent(patch, main):
    """Per slot (E,C): L2 norm of the solve's world tangential impulses (E,C,3) over the slot's patch."""
    squares = np.zeros((patch.shape[0], max(patch.max(initial=-1) + 1, 1)), dtype=main.dtype)
    env, slot = np.nonzero(patch >= 0)
    np.add.at(squares, (env, patch[env, slot]), (main[env, slot] ** 2).sum(axis=-1))
    spent = np.zeros(patch.shape, dtype=main.dtype)
    spent[env, slot] = np.sqrt(squares[env, patch[env, slot]])
    return spent


def step(model, data, *, device):
    """Correction hook of the NoSlip schedule: the fields it changes after the Newton solve; the correction runs
    on ``device`` (the Sim's: its NumPy reference on ``"cpu"``, its kernel on ``"simulator"``)."""
    state, args, linear, angular, load, valid = _noslip.solved(model, data)
    frame = args['frame']
    patch, _ = _pgs.patches(state, valid)
    main = _noslip.world(frame, np.where(valid[..., None], load[..., 1:3], 0))
    _, impulse, _ = ops.run(
        'noslip_patch_motion', args['cvel'], data.xipos, args['inv_mass'], args['inv_inertia'], args['body_id'], data.contact_pos, frame,
        valid, patch, np.where(valid, load[..., 0], 0), np.where(valid, data.contact_friction[..., 0], 0),
        _spent(patch, main), device=device)
    change = np.einsum('eci,ecki->eck', impulse, frame[..., 1:3, :])
    return _noslip.commit(state, data, _noslip.generalized(args, linear, angular, impulse), change)
