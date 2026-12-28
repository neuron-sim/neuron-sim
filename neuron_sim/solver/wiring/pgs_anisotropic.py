"""pgs_anisotropic in place of pgs_rigid_step: the contact part of the PGS solve with anisotropic friction.

The material axis of each contact is its first frame tangent; the two coefficients are the contact's
two sliding frictions. Twist and rolling rows are not solved. The history keeps the three point
impulses in the first three columns of ``pgs_contact_impulse``. The operator runs on the Sim's device: its
NumPy reference on ``"cpu"``, its kernel on ``"simulator"`` and ``"trainium"``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _kernel_ports

NAME = 'pgs_anisotropic'


def solve(device, cvel, inv_mass, inv_inertia, body_id, arm, normal, material, contact_id, valid, friction,
          iterations, history=None):
    """Final frame impulses (E,C,3) and the contact history of the operator on ``device``.

    The arguments are those of the NumPy reference; on ``"reference"`` (cpu) it runs, on ``"sim"`` and
    ``"trn"`` the kernel (``old_valid`` false for a cold start).
    """
    if device == 'reference':
        result = ops.reference(NAME)(cvel, inv_mass, inv_inertia, body_id, arm, normal, material, contact_id, valid,
                                     friction, iterations, history)
        return result.impulse, tuple(result.history)
    nenv, ncon = valid.shape
    dtype = cvel.dtype
    if not ncon:
        return (np.zeros((nenv, 0, 3), dtype),
                (np.zeros((nenv, 0), contact_id.dtype), np.zeros((nenv, 0), bool), np.zeros((nenv, 0, 3, 3), dtype),
                 np.zeros((nenv, 0, 3), dtype)))
    if history is None:
        old = (np.zeros((nenv, ncon), np.int32), np.zeros((nenv, ncon), bool), np.zeros((nenv, ncon, 3, 3), dtype),
               np.zeros((nenv, ncon, 3), dtype))
    else:
        old = tuple(history)
    nhistory = old[1].shape[1]
    ports = dict(cvel=cvel, inv_mass=inv_mass, inv_inertia=inv_inertia, body_id=body_id, arm=arm, normal=normal,
                 material=material, contact_id=contact_id, valid=valid, friction=friction, old_id=old[0],
                 old_valid=old[1], old_frame=old[2], old_impulse=old[3])
    out = _kernel_ports.per_env(NAME, device, ports, {
        'history_id': ((ncon,), contact_id.dtype), 'live': ((ncon,), bool), 'frame': ((ncon, 3, 3), dtype),
        'impulse': ((iterations + 1, ncon, 3), dtype)}, nbody=cvel.shape[1], ncon=ncon, iterations=int(iterations),
        nhistory=nhistory)
    impulse = out['impulse'][:, -1]
    return impulse, (out['history_id'], out['live'], out['frame'], impulse.copy())


def step(state, args, *, device):
    """Contact hook of the PGS solve: world point impulses, torques and the contact history."""
    data = state.data
    valid, frame = args['valid'], args['frame']
    friction = np.where((valid & (data.contact_dim > 1))[..., None], data.contact_friction[..., :2], 0)
    history = args['history']
    if history is not None:
        history = history._replace(impulse=history.impulse[..., :3])
    result, cache = solve(device, args['cvel'], args['inv_mass'], args['inv_inertia'], args['body_id'], args['arm'],
                          frame[..., 0, :], frame[..., 1, :], args['contact_id'], valid, friction, args['iterations'],
                          history)
    contact_id, live, cache_frame, cache_impulse = cache
    impulse = np.zeros((*cache_impulse.shape[:-1], 6), dtype=cache_impulse.dtype)
    impulse[..., :3] = cache_impulse
    point = np.einsum('eci,ecij->ecj', result, cache_frame)
    history = ops.reference('pgs_rigid_step', 'ContactHistory')
    return point, np.zeros_like(point), history(contact_id, live, cache_frame, impulse)
