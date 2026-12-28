"""noslip_sweep in place of noslip_step: sequential friction-disk correction on the generalized velocity.

After the Newton solve, each contact with tangent rows (condim 3 or more) gets two generalized
tangent rows, the relative point velocity along its contact tangents, and the response M^-1 J^T.
The tangential impulses of the solve seed the sweep (the solved velocity already holds them); the
sweep keeps each within the disk of radius mu * normal impulse (first sliding coefficient) and
its change is added to the solve's constraint force.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.rigid.core.solve_m import reference as solve_m
from neuron_sim.solver.wiring import _noslip

READS = _noslip.READS


def step(model, data, *, device):
    """Correction hook of the NoSlip schedule: the fields it changes after the Newton solve; the sweep runs on
    ``device`` (the Sim's: its NumPy reference on ``"cpu"``, its kernel on ``"simulator"``)."""
    state, args, linear, angular, load, valid = _noslip.solved(model, data)
    nenv, ncon = valid.shape
    jacobian = _noslip.rows(args, linear, angular, args['frame'][..., 1:3, :])
    jacobian = np.where(valid[..., None, None], jacobian, 0)
    response = solve_m.solve(state.model, data.qLD, data.qLDiagInv, jacobian.reshape(nenv, 2 * ncon, -1))
    response = response.reshape(jacobian.shape).swapaxes(-1, -2)
    friction = np.where(valid, data.contact_friction[..., 0], 0)
    seed = np.where(valid[..., None], load[..., 1:3], 0)
    change, _, _, _ = ops.run(
        'noslip_sweep', _noslip.velocity(state, data), np.where(valid, load[..., 0], 0), jacobian, response, friction,
        seed, valid, int(model.opt.noslip_iterations), device=device)
    return _noslip.commit(state, data, np.einsum('eckv,eck->ev', jacobian, change), change)
