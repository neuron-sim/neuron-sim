"""pgs_normal_patch in place of pgs_rigid_step: frictionless block PGS per contact patch.

A patch is the set of contacts of one geom pair in this step, in slot order; it is found again
every step. No friction and no warm start: the contact history is written empty every step. The operator runs on the Sim's device: its NumPy reference on
``"cpu"``, its kernel on ``"simulator"`` and ``"trainium"``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _kernel_ports, _pgs

NAME = 'pgs_normal_patch'


def solve(device, body_id, normal, arm, valid, cvel, inv_mass, inv_inertia, iterations):
    """Packed normal impulses (E,P,R) and exit body velocities (E,B,6) of the operator on ``device``: the NumPy
    reference on ``"reference"`` (cpu), the kernel on ``"sim"`` and ``"trn"``; the arguments are the reference's."""
    if device == 'reference':
        impulse, velocity, _, _ = ops.reference(NAME)(body_id, normal, arm, valid, cvel, inv_mass, inv_inertia,
                                                      iterations)
        return impulse, velocity
    _, patches, width = valid.shape
    nbody = cvel.shape[1]
    ports = dict(body_id=body_id, normal=normal, arm=arm, valid=valid, cvel=cvel, inv_mass=inv_mass,
                 inv_inertia=inv_inertia)
    out = _kernel_ports.per_env(NAME, device, ports, {'impulse': ((patches, width), cvel.dtype),
                                                      'cvel': ((nbody, 6), cvel.dtype)},
                                bodies=nbody, patches=patches, width=width, iterations=int(iterations))
    return out['impulse'], out['cvel']


def normal(state, args, device):
    """Normal impulse per contact (E,C), body velocities after the normal solve and patch index (E,C)."""
    valid, frame = args['valid'], args['frame']
    patch, row = _pgs.patches(state, valid)
    impulse, velocity = solve(
        device, _pgs.pack(args['body_id'], patch, row), _pgs.pack(frame[..., 0, :], patch, row),
        _pgs.pack(args['arm'], patch, row), _pgs.pack(valid, patch, row), args['cvel'], args['inv_mass'],
        args['inv_inertia'], args['iterations'])
    return _pgs.unpack(impulse, patch, row), velocity, patch


def step(state, args, *, device):
    """Contact hook of the PGS solve: world point impulses, torques and the contact history."""
    impulse, _, _ = normal(state, args, device)
    point = impulse[..., None] * args['frame'][..., 0, :]
    return point, np.zeros_like(point), _pgs.empty_history(state.data)
