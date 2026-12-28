"""Binds the joint equalities of the model to tgs_polynomial_joint and updates qvel."""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _coordinates
from neuron_sim.types import EqType


def run(sim, qpos, qvel, eq_active, qLD, qLDiagInv, *, substeps, iterations):
    """Solve every joint equality ``q1 - q1ref = P(q2 - q2ref)`` before the step, writing only ``qvel``.

    Rows are the model's joint equalities between two hinge or slide joints, in model order, with
    their polynomial coefficients, the reference configuration ``qpos0`` and the active flags of the
    simulation. A joint equality on one joint only is refused. The inverse mass is the diagonal of
    ``M^-1`` on the coupled DOFs, from the factored mass matrix of the last computed positions
    (``qLD``, ``qLDiagInv``); the operator takes one weight per coordinate. The step advances the
    positions. The operator runs on the Sim's device (its kernel on ``"simulator"`` and ``"trainium"``).
    Returns the new ``qvel`` with the operator's ``PolynomialJointTrace``.
    """
    dtype = qvel.dtype
    model = sim._model.cast(dtype)
    ids = np.flatnonzero(np.asarray(model.eq_type) == EqType.JOINT)
    if not len(ids):
        raise ValueError('tgs_polynomial_joint: the model has no joint equality')
    first, second = np.asarray(model.eq_obj1id)[ids], np.asarray(model.eq_obj2id)[ids]
    single = ids[second < 0]
    if len(single):
        raise ValueError(f'tgs_polynomial_joint: joint equalities {single.tolist()} name one joint; '
                         'the operator couples two joints')
    used = np.unique(np.concatenate((first, second)))
    qpos_address, dof_address = _coordinates.scalar_joints(model, used, 'tgs_polynomial_joint')
    pairs = np.stack((np.searchsorted(used, first), np.searchsorted(used, second)), axis=1)
    result = ops.run(
        'tgs_polynomial_joint', qpos[:, qpos_address], qvel[:, dof_address],
        _coordinates.inverse_mass_diagonal(model, qLD, qLDiagInv, dof_address, 'tgs_polynomial_joint',
                                            sim), pairs,
        model.eq_data[ids, :5], model.opt.timestep, int(substeps), int(iterations),
        eq_active=eq_active[:, ids], qpos0=model.qpos0[qpos_address], device=sim._device)
    velocity = qvel.copy()
    velocity[:, dof_address] = result.qvel[..., -1]
    return {'qvel': velocity, 'trace': result}
