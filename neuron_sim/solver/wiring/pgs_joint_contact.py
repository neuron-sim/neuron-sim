"""pgs_joint_contact in place of the whole PGS solve: equalities, limits and friction contacts in one sweep.

Equality and limit rows are written in body space over all bodies and aim at the targets of the PGS
solve (J v + dt aref); each contact is a normal and two tangent rows from its frame with its sliding
friction, aiming at zero relative velocity. The model's moving bodies each have one free joint;
nothing is warm started and the PGS histories are written empty. The operator and the contact rows
(pgs_body_response) run on the Sim's device: their NumPy references on ``"cpu"``, their kernels on
``"simulator"`` and ``"trainium"`` (``ops.run``).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _pgs
from neuron_sim.types import ConstraintType


def solve(device, cvel, inv_mass, inv_inertia, efc_J, bias, eq_active, limit_active, contact_active, friction,
          iterations):
    """The operator's result on ``device`` (``ops.run``): its NumPy reference on ``"reference"`` (cpu), its kernel
    entry on ``"sim"`` and ``"trn"``."""
    return ops.run('pgs_joint_contact', cvel, inv_mass, inv_inertia, efc_J, bias, eq_active, limit_active,
                   contact_active, friction, iterations, device=device)


def check(model):
    """Refuse models whose rows this variant cannot solve."""
    _pgs.free_joint_model(model, "pgs_solve='joint_contact'")


def step(state, delta, *, device):
    """Solve hook of the PGS solve: generalized impulse (E,V) and no further state."""
    data = state.data
    args, linear, angular = _pgs.free(state, delta)
    kinds = data.efc_type[0]
    equality = np.flatnonzero(kinds == ConstraintType.EQUALITY)
    limit = np.flatnonzero(np.isin(kinds, _pgs.LIMITS))
    rows = np.concatenate((equality, limit))
    width = state.model.nbody * 6          # body-space row width; explicit, since either row set may be empty
    covectors = _pgs.body_rows(state, linear, angular, rows).reshape(data.nenv, len(rows), width)
    contact, _ = _pgs.contact_rows(args, device)
    valid = args['valid']
    jac = np.concatenate((covectors, contact.reshape(data.nenv, 3 * valid.shape[1], width)), axis=1)
    bias = np.concatenate((-_pgs.targets(state, rows), np.zeros((data.nenv, 3 * valid.shape[1]), data.dtype)),
                          axis=1)
    result = solve(
        device, args['cvel'], args['inv_mass'], args['inv_inertia'], jac, bias, data.efc_active[:, equality],
        data.efc_active[:, limit], valid, args['friction'][..., 0], state.model.opt.iterations)
    impulse = np.einsum('erv,er->ev', data.efc_J[:, equality], result.equality.impulse)
    impulse += np.einsum('erv,er->ev', data.efc_J[:, limit], result.limit.impulse)
    wrench = np.einsum('ecrk,ecr->ek', contact.reshape(*valid.shape, 3, width), result.contact.impulse)
    impulse += _pgs.generalized(linear, angular, wrench.reshape(*args['cvel'].shape))
    return impulse, {}
