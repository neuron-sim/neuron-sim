"""pgs_polynomial_joint in place of the mixed scan for the joint equalities of the PGS solve.

Each joint equality q1 - q1_0 = P(q2 - q2_0) (``eq_data`` holds the five ascending coefficients)
is solved on its two hinge or slide coordinates, relative to ``qpos0``, with the diagonal of the
generalized inverse mass and the target speed -beta * error / timestep. The previous impulses of
the same rows seed the scan and the impulses are kept as the rows' history.

The operator runs on the Sim's device: on ``"cpu"`` its NumPy reference, on ``"simulator"`` its kernel,
built once per joint topology and sweep count and launched with ``ops.launch``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _coordinates, _kernel_ports, _pgs
from neuron_sim.types import EqType

FAMILIES = ('joint_equality',)
READS = ('qpos',)
NAME = "pgs_rows='polynomial_joint'"


def _joints(model):
    equalities = np.flatnonzero(np.asarray(model.eq_type) == EqType.JOINT)
    pairs = np.stack((np.asarray(model.eq_obj1id)[equalities], np.asarray(model.eq_obj2id)[equalities]), axis=-1)
    return np.unique(pairs[pairs >= 0])


def check(model):
    """Refuse joint equalities on joints that are not hinge or slide joints."""
    _coordinates.scalar_joints(model, _joints(model), NAME)


def step(state, args, *, beta, device):
    """Row-family hook of the PGS solve: rows taken, generalized impulse (E,V), impulses to keep (E,R)."""
    model, data = state.model, state.data
    rows = _pgs.family_rows(state, FAMILIES)
    generalized = np.zeros_like(args['qvel'])
    if not rows.any():
        return rows, generalized, None
    equalities = _pgs.row_ids(state, rows)
    joints = _joints(model)
    qposadr, dofadr = _coordinates.scalar_joints(model, joints, NAME)
    ends = np.stack((model.eq_obj1id[equalities], model.eq_obj2id[equalities]), axis=-1)
    joint_id = np.where(ends >= 0, np.searchsorted(joints, ends), -1)
    previous, _ = _pgs.seed(args)
    arrays = (data.qpos[:, qposadr] - model.qpos0[qposadr], args['qvel'][:, dofadr],
              args['inv_mass'][:, dofadr, dofadr], joint_id, model.eq_data[equalities, :5],
              args['efc_active'][:, rows], previous[:, rows])
    if device == 'reference':
        result = ops.reference('pgs_polynomial_joint')(*arrays, beta, state.dt, args['iterations'])
        jac, impulse = result.efc_J, result.impulse
    else:
        jac, impulse = _launch(device, arrays, beta, state.dt, args['iterations'])
    generalized[:, dofadr] = np.einsum('erj,er->ej', jac, impulse)
    return rows, generalized, _pgs.scatter(impulse, rows)


def _launch(device, arrays, beta, dt, iterations):
    """The operator's row Jacobians (E,R,J) and impulses (E,R) from its kernel."""
    qpos, qvel, inv_mass, joint_id, polycoef, active, warmstart = arrays
    nenv, njoint = qpos.shape
    count, dtype = len(joint_id), qvel.dtype
    scalar = {name: np.full(nenv, value, dtype) for name, value in (('beta', beta), ('dt', dt))}
    result = _kernel_ports.launch(
        'pgs_polynomial_joint', device, dict(njoint=njoint, joint_id=np.asarray(joint_id), iterations=int(iterations)),
        dict(qpos=qpos, qvel=qvel, inv_mass=inv_mass, polycoef=np.broadcast_to(polycoef, (nenv, count, 5)),
             efc_active=active, warmstart=warmstart, **scalar),
        {'efc_J': ((nenv, count, njoint), dtype), 'impulse': ((nenv, count), dtype)})
    return result['efc_J'], result['impulse']
