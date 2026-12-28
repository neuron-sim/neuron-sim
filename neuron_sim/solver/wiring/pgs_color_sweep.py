"""pgs_color_sweep in place of pgs_rigid_step: graph-colored contact PGS from zero impulse.

Sliding friction only (no twist or rolling rows) and no warm start: the contact history is written
empty every step. The operator runs on the Sim's device: its NumPy reference on ``"cpu"``, its kernel on
``"simulator"`` and ``"trainium"``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _kernel_ports, _pgs

NAME = 'pgs_color_sweep'


def solve(device, cvel, inv_mass, inv_inertia, body_id, arm, frame, valid, friction, iterations):
    """Contact impulses (E,C,3) of the operator on ``device``: the NumPy reference on ``"reference"`` (cpu),
    the kernel on ``"sim"`` and ``"trn"``; the arguments are the reference's."""
    if device == 'reference':
        return ops.reference(NAME)(cvel, inv_mass, inv_inertia, body_id, arm, frame, valid, friction,
                                   iterations).impulse
    ports = dict(cvel=cvel, inv_mass=inv_mass, inv_inertia=inv_inertia, body_id=body_id, arm=arm, frame=frame,
                 valid=valid, friction=friction)
    nslot = valid.shape[1]
    return _kernel_ports.per_env(NAME, device, ports, {'impulse': ((nslot, 3), cvel.dtype)}, nbody=cvel.shape[1],
                                 nslot=nslot, iterations=int(iterations))['impulse']


def step(state, args, *, device):
    """Contact hook of the PGS solve: world point impulses, torques and the contact history."""
    frame = args['frame']
    impulse = solve(device, args['cvel'], args['inv_mass'], args['inv_inertia'], args['body_id'], args['arm'], frame,
                    args['valid'], args['friction'][..., 0], args['iterations'])
    point = np.einsum('eci,ecij->ecj', impulse, frame)
    return point, np.zeros_like(point), _pgs.empty_history(state.data)
