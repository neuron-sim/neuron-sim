"""pgs_normal_patch then pgs_patch in place of pgs_rigid_step: patch normals, then patch friction.

The patches are those of pgs_normal_patch (contacts of one geom pair). All contacts of a patch share
one friction ball of radius mu times their summed normal impulse; mu is the sliding friction of the
patch's first contact. No warm start: the contact history is written empty every step. Both operators and the contact rows (pgs_body_response) run on the Sim's device:
their NumPy references on ``"cpu"``, their kernels on ``"simulator"`` and ``"trainium"``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _kernel_ports, _pgs
from neuron_sim.solver.wiring import pgs_normal_patch

NAME = 'pgs_patch'


def solve(device, cvel, jac, response, valid, patch_id, normal_impulse, friction, iterations):
    """Tangent impulses (E,C,2) of the operator on ``device``: the NumPy reference on ``"reference"`` (cpu), the
    kernel on ``"sim"`` and ``"trn"``; the arguments are the reference's."""
    if device == 'reference':
        return ops.reference(NAME)(cvel, jac, response, valid, patch_id, normal_impulse, friction, iterations)[0]
    nslot, npatch = valid.shape[1], friction.shape[1]
    ports = dict(cvel=cvel, jac=jac, response=response, valid=valid, patch_id=patch_id,
                 normal_impulse=normal_impulse, friction=friction)
    return _kernel_ports.per_env(NAME, device, ports, {'impulse': ((nslot, 2), cvel.dtype)}, nbody=cvel.shape[1],
                                 nslot=nslot, npatch=npatch, iterations=int(iterations))['impulse']


def step(state, args, *, device):
    """Contact hook of the PGS solve: world point impulses, torques and the contact history."""
    valid, frame = args['valid'], args['frame']
    load, velocity, patch = pgs_normal_patch.normal(state, args, device)
    jac, response = _pgs.contact_rows(args, device)
    first = np.zeros((len(patch), patch.max(initial=-1) + 1), dtype=frame.dtype)
    env, slot = np.nonzero(patch >= 0)
    for index in range(len(env) - 1, -1, -1):
        first[env[index], patch[env[index], slot[index]]] = args['friction'][env[index], slot[index], 0]
    tangent = solve(device, velocity, jac[:, :, 1:], response[:, :, 1:], valid, patch, load, first,
                    args['iterations'])
    local = np.concatenate((load[..., None], tangent), axis=-1)
    point = np.einsum('eci,ecij->ecj', local, frame)
    return point, np.zeros_like(point), _pgs.empty_history(state.data)
