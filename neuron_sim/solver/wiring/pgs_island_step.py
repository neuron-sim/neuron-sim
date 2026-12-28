"""pgs_island_step in place of the whole PGS solve: scalar PGS per dynamic rigid-body island.

Every assembled row is a scalar row between two bodies, written in body space: equalities are free,
joint and tendon limits and pyramidal contact rows are nonnegative. Equality and limit rows aim at
the targets of the PGS solve (J v + dt aref); contact rows at zero relative velocity. The model's
moving bodies each have one free joint and its contacts use pyramidal cones; nothing is warm started
and the PGS histories are written empty. The operator runs on the Sim's device: its NumPy reference on
``"cpu"``, its kernel on ``"simulator"`` and ``"trainium"``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _kernel_ports, _pgs
from neuron_sim.types import ConstraintType

_SCALAR = (*_pgs.MIXED, ConstraintType.CONTACT_FRICTIONLESS, ConstraintType.CONTACT_PYRAMIDAL)
_UNILATERAL = (*_pgs.LIMITS, ConstraintType.CONTACT_FRICTIONLESS, ConstraintType.CONTACT_PYRAMIDAL)
NAME = 'pgs_island_step'


def solve(device, cvel, inv_mass, inv_inertia, body_id, efc_J, bias, efc_active, unilateral, iterations):
    """Row impulses (E,R) of the operator on ``device``: the NumPy reference on ``"reference"`` (cpu), the kernel
    on ``"sim"`` and ``"trn"``; the arguments are the reference's."""
    if device == 'reference':
        return ops.reference(NAME)(cvel, inv_mass, inv_inertia, body_id, efc_J, bias, efc_active, unilateral,
                                   iterations).impulse
    rows = efc_active.shape[1]
    ports = dict(cvel=cvel, inv_mass=inv_mass, inv_inertia=inv_inertia, body_id=body_id, efc_J=efc_J, bias=bias,
                 efc_active=efc_active, unilateral=unilateral)
    return _kernel_ports.per_env(NAME, device, ports, {'impulse': ((rows,), cvel.dtype)}, bodies=cvel.shape[1],
                                 rows=rows, iterations=int(iterations))['impulse']


def check(model):
    """Refuse models whose rows this variant cannot solve."""
    _pgs.free_joint_model(model, "pgs_solve='island_step'", pyramidal=True)


def step(state, delta, *, device):
    """Solve hook of the PGS solve: generalized impulse (E,V) and no further state."""
    data = state.data
    args, linear, angular = _pgs.free(state, delta)
    rows = np.arange(data.efc_J.shape[1])
    active = data.efc_active & np.isin(data.efc_type, _SCALAR)
    covectors = _pgs.body_rows(state, linear, angular, rows)
    body_id, jac = _pgs.endpoints(state, covectors, active, rows)
    mixed = np.isin(data.efc_type, _pgs.MIXED)
    bias = np.where(active & mixed, -_pgs.targets(state, rows), 0)
    unilateral = np.isin(data.efc_type, _UNILATERAL)
    impulse = solve(device, args['cvel'], args['inv_mass'], args['inv_inertia'], body_id, jac, bias, active,
                    unilateral, state.model.opt.iterations)
    return np.einsum('erv,er->ev', data.efc_J, np.where(active, impulse, 0)), {}
