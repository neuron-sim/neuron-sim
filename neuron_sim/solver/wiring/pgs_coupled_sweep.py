"""pgs_coupled_sweep in place of the mixed scan: every equality, limit and friction-loss row of the PGS solve.

The rows are solved as one box-constrained block on the dense row matrix A = J M^-1 J^T with the
right side target - J v (free velocity v): equalities are free, limits nonnegative, friction loss
bounded by +/- timestep * frictionloss. The previous impulses of the same rows seed the sweep and
the impulses are kept as the rows' history.

The operator runs on the Sim's device: on ``"cpu"`` its NumPy reference, on ``"simulator"`` its kernel,
built once per row count and sweep count and launched with ``ops.launch``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _kernel_ports, _pgs

FAMILIES = _pgs.FAMILIES


def step(state, args, *, device):
    """Row-family hook of the PGS solve: rows taken, generalized impulse (E,V), impulses to keep (E,R)."""
    rows = _pgs.family_rows(state, FAMILIES)
    active = args['efc_active'] & rows
    jac = np.where(active[..., None], args['efc_J'], 0)
    matrix = np.einsum('erv,evw,esw->ers', jac, args['inv_mass'], jac)
    rhs = args['target_vel'] - np.einsum('erv,ev->er', jac, args['qvel'])
    friction = np.isin(args['efc_type'], _pgs.FRICTION)
    limit = np.isin(args['efc_type'], _pgs.LIMITS)
    cap = args['timestep'][:, None] * np.where(active & friction, args['efc_frictionloss'], 0)
    lower = np.where(friction, -cap, np.where(limit, 0, -np.inf)).astype(jac.dtype)
    upper = np.where(friction, cap, np.inf).astype(jac.dtype)
    previous, _ = _pgs.seed(args)
    order, iterations = np.arange(active.shape[1]), args['iterations']
    if device == 'reference':
        force, _, _ = ops.reference('pgs_coupled_sweep')(matrix, rhs, lower, upper, previous, active, order,
                                                         iterations)
    elif not active.shape[1]:
        force = np.zeros_like(previous)          # no rows: nothing to launch
    else:
        force = _kernel_ports.launch(
            'pgs_coupled_sweep', device, dict(order=tuple(order.tolist()), iterations=int(iterations)),
            dict(matrix=matrix, rhs=rhs, lower=lower, upper=upper, efc_force=previous, efc_active=active),
            {'efc_force': (previous.shape, previous.dtype)})['efc_force']
    return rows, np.einsum('erv,er->ev', jac, force), force
