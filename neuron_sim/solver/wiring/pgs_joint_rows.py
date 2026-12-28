"""pgs_joint_rows in place of the mixed scan for the connect, weld and joint-limit rows of the PGS solve.

On models whose moving bodies each have one free joint the rows are written in body space (one
per-body change of coordinates of ``efc_J``) and scanned in row order toward the targets of the PGS
solve, J v + timestep * aref: equalities free, limits nonnegative. The previous impulses of the same
rows seed the scan and the impulses are kept as the rows' history.

The operator runs on the Sim's device: on ``"cpu"`` its NumPy reference, on ``"simulator"`` its kernel,
built once per body count, row order and sweep count and launched with ``ops.launch``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _kernel_ports, _pgs
from neuron_sim.types import ConstraintType

FAMILIES = ('body_equality', 'joint_limit')


def check(model):
    """Refuse models whose rows cannot be written in body space."""
    _pgs.free_joint_model(model, "pgs_rows='joint_rows'", frictionloss=True)


def step(state, args, *, device):
    """Row-family hook of the PGS solve: rows taken, generalized impulse (E,V), impulses to keep (E,R)."""
    data = state.data
    rows, index, bodies, jac, response = _pgs.body_family(state, args, FAMILIES)
    if not rows.any():
        return rows, np.zeros_like(args['qvel']), None
    limit = data.efc_type[:, index] == ConstraintType.LIMIT_JOINT
    lower = np.where(limit, 0, -np.inf).astype(data.dtype)
    upper = np.full(lower.shape, np.inf, dtype=data.dtype)
    previous, kept = _pgs.seed(args)
    ports = dict(cvel=bodies['cvel'], efc_J=jac, response=response, target=_pgs.targets(state, index), lower=lower,
                 upper=upper, efc_active=args['efc_active'][:, rows], initial_impulse=previous[:, rows],
                 initial_valid=kept[:, rows])
    order = np.arange(len(index))
    if device == 'reference':
        impulse = ops.reference('pgs_joint_rows')(**ports, order=order, iterations=args['iterations']).impulse
    else:
        impulse = _kernel_ports.launch(
            'pgs_joint_rows', device,
            dict(nbody=bodies['cvel'].shape[1], order=tuple(order.tolist()), iterations=int(args['iterations'])),
            ports, {'impulse': (lower.shape, data.dtype)})['impulse']
    return rows, np.einsum('erv,er->ev', data.efc_J[:, index], impulse), _pgs.scatter(impulse, rows)
