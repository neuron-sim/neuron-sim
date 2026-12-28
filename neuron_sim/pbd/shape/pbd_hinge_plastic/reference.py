"""Continuous signed bending with plastic rest angles and compliant projection."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_dihedral.reference import _dihedral_gradients
from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class HingeHistory(NamedTuple):
    hinge_id: np.ndarray
    hinges: np.ndarray
    active: np.ndarray
    angle: np.ndarray
    rest_angle: np.ndarray


class PlasticHingeStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    plastic_increment: np.ndarray
    responsive: np.ndarray
    history: HingeHistory


def _geometry(points, weights, previous):
    finite = np.isfinite(points).all(axis=(-2, -1))
    principal, gradient, valid = _dihedral_gradients(np.where(finite[:, None, None], points, 0))
    response = np.sum(weights * np.sum(gradient * gradient, axis=-1), axis=-1)
    usable = valid & (response > 0)
    delta = principal - previous
    turns = np.trunc(delta / (2 * np.pi))
    remainder = delta - turns * (2 * np.pi)
    turns += (remainder >= np.pi).astype(points.dtype) - (remainder < -np.pi).astype(points.dtype)
    angle = principal - turns * (2 * np.pi)
    return np.where(usable, angle, previous), gradient, response, usable


def pbd_hinge_plastic(timestep, position, velocity, acceleration, inv_mass, rest_angle,
                      yield_min, yield_max, compliance, hinges, valid, constraint_valid,
                      iterations, substeps, hinge_id, *, history=None, reset=False) -> PlasticHingeStep:
    """Advance (E,P,3) particles with shared (H,4) oriented hinges ABC/BAD.

    Angles in radians increase about AB. Lift each sample to within [-pi,pi)
    of the previous angle, starting at rest_angle. Transfer the predicted
    excess outside [yield_min,yield_max] once per substep, even at zero
    sweeps. Jacobi sweeps share this target and accumulate multipliers.
    Each sweep scales a hinge's multiplier change by the reciprocal of the
    largest number of solved hinges at any of its nodes, then accumulates the
    multiplier and moves the nodes by that same change: a plain sum over-shoots
    by up to a node's hinge count, a divergent iteration on a mesh, while the
    scaled change keeps multiplier and motion consistent, so a compliant hinge
    settles at its compliance.
    Hinges hold no lengths. Without stretch rows a pinned sheet falls freely
    under gravity, and nodes the projection sets moving keep going: on a
    10 x 10 sheet held at two corners and no gravity, triangles shrank below
    a thousandth of their rest area and their hinges, undefined there, blew
    up after 170 steps. That is the missing stretch stiffness, not the projection;
    run hinges with stretch rows.
    All diagnostics describe the last substep; history stores final angles.

    Material arrays and constraint_valid are (E,H). Integer IDs broadcast
    from (H,) or are (E,H); boolean reset is scalar or (E,). Only the same
    slot, ID and ordered endpoints retain history. Disabled or invalid slots
    clear it. Zero edge, zero face area or zero weighted gradient (including
    all fixed) at prediction freezes history and skips projection.
    """
    for count, minimum in ((iterations, 0), (substeps, 1)):
        if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count < minimum:
            raise ValueError('expected nonnegative iterations and positive substeps')
    step = np.asarray(timestep, dtype=position.dtype) / position.dtype.type(substeps)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected finite positive scalar step')
    if hinges.ndim != 2 or hinges.shape[1] != 4 or hinges.dtype.kind not in 'iu':
        raise ValueError('expected integer hinge quadruples')
    if np.any(hinges < 0) or np.any(hinges >= position.shape[1]):
        raise ValueError('particle index out of range')
    shape = (len(position), len(hinges))
    if constraint_valid.shape != shape or constraint_valid.dtype != np.bool_:
        raise ValueError('expected (E,H) boolean constraint mask')
    if hinge_id.dtype.kind not in 'iu' or hinge_id.shape not in ((len(hinges),), shape):
        raise ValueError('expected shared or batched integer hinge IDs')
    ids = np.broadcast_to(hinge_id, shape)
    reset = np.asarray(reset)
    if reset.dtype != np.bool_ or reset.shape not in ((), (len(position),)):
        raise ValueError('expected scalar or per-environment boolean reset')
    active = constraint_valid & valid[:, hinges].all(axis=-1)
    for field in (rest_angle, yield_min, yield_max, compliance):
        if field.shape != shape or field.dtype != position.dtype or not np.isfinite(field[active]).all():
            raise ValueError('expected finite active (E,H) parameters in particle precision')
    if np.any(yield_min[active] > 0) or np.any(yield_max[active] < 0) or np.any(compliance[active] < 0):
        raise ValueError('yield interval must contain zero and compliance must be nonnegative')

    angle = rest_angle.copy()
    target = rest_angle.copy()
    if history is not None and history.hinge_id.shape == shape:
        if any(field.shape != shape or field.dtype != position.dtype for field in (history.angle, history.rest_angle)):
            raise ValueError('incompatible hinge history')
        keep = active & history.active & ~reset[..., None] & (ids == history.hinge_id)
        keep &= (hinges == history.hinges).all(axis=1)
        angle[keep] = history.angle[keep]
        target[keep] = history.rest_angle[keep]

    env, slot = np.nonzero(active)
    nodes = env[:, None], hinges[slot]
    weights = inv_mass[nodes]
    alpha = compliance[active] / (step * step)
    unit_mass = np.where(inv_mass > 0, 1, inv_mass)
    responsive = np.zeros(shape, bool)
    increment = np.zeros_like(target)
    multiplier = np.zeros_like(target)
    for _ in range(substeps):
        prediction = pbd_predict(step, position, velocity, unit_mass, acceleration, (0, 0, 0), valid)
        projected = prediction.predicted_position.copy()
        current, gradient, response, usable = _geometry(projected[nodes], weights, angle[active])
        responsive[active] = usable
        trial = current - target[active]
        excess = np.where(usable, trial - np.clip(trial, yield_min[active], yield_max[active]), 0)
        increment[active] = excess
        target[active] += excess
        accumulated = np.zeros_like(current)
        solve = usable
        for _ in range(iterations):
            residual = current - target[active] + alpha * accumulated
            change = np.zeros_like(current)
            np.divide(-residual, response + alpha, out=change, where=solve)
            count = np.zeros(projected.shape[:-1], projected.dtype)
            np.add.at(count, nodes, np.broadcast_to(solve[:, None], weights.shape))
            change *= pbd_row_scale(count[nodes], change.dtype)
            accumulated += change
            total = np.zeros_like(projected)
            np.add.at(total, nodes, (weights * change[:, None])[..., None] * gradient)
            np.add(projected, total, out=projected, where=total != 0)
            current, gradient, response, solve = _geometry(projected[nodes], weights, current)
            solve &= usable
        angle[active] = np.where(usable, current, angle[active])
        multiplier[active] = accumulated
        velocity = pbd_velocity_recovery(step, position, projected, inv_mass, valid)
        position = projected
    snapshot = HingeHistory(ids.copy(), hinges.copy(), active, angle, target)
    return PlasticHingeStep(prediction.predicted_position, position, velocity, multiplier,
                            increment, responsive, snapshot)
