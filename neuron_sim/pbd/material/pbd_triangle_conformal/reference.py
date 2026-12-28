"""Joint compliant projection of the trace-free triangle metric."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_shear.reference import _material_inverse
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class ConformalStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray


def _conformal_gradients(points, inverse):
    """Return two metric residuals and their (...,2,3,3) nodal gradients."""
    tangents = inverse @ (points[..., 1:, :] - points[..., :1, :])
    first, second = np.moveaxis(tangents, -2, 0)
    orthogonal = np.sum(first * second, axis=-1)
    equal_scale = 0.5 * np.sum(first**2 - second**2, axis=-1)
    derivatives = np.stack((second, first, first, -second), axis=-2)
    derivatives = derivatives.reshape(first.shape[:-1] + (2, 2, 3))
    edges = inverse.swapaxes(-1, -2)[..., None, :, :] @ derivatives
    gradients = np.concatenate((-edges.sum(axis=-2, keepdims=True), edges), axis=-2)
    return np.stack((orthogonal, equal_scale), axis=-1), gradients


def _joint_delta(residual, gradients, weights, alpha, multiplier):
    """Solve the symmetric two-relation XPBD system, omitting zero responses."""
    left, right = np.moveaxis(gradients, -3, 0)
    diagonal = np.sum(weights[..., None, :] * np.sum(gradients**2, axis=-1), axis=-1)
    cross = np.sum(weights * np.sum(left * right, axis=-1), axis=-1)
    responsive = diagonal > 0
    first, second = np.moveaxis(np.where(responsive, diagonal + alpha, 1), -1, 0)
    rhs = np.where(responsive, -(residual + alpha * multiplier), 0)
    determinant = first * second - cross**2
    numerator = rhs * np.stack((second, first), axis=-1) - cross[..., None] * rhs[..., ::-1]
    return np.divide(numerator, determinant[..., None], out=np.zeros_like(rhs), where=determinant[..., None] > 0)


def pbd_triangle_conformal(timestep, position, velocity, acceleration, inv_mass, reference, compliance,
                           triangles, valid, constraint_valid, iterations) -> ConformalStep:
    """Project (E,P,3) particles using shared (F,3) indices and (E,F,3,2) local coordinates.

    Compliance and accumulated multipliers are (E,F,2), ordered by tangent
    dot product and half squared-length difference. All faces read the same
    snapshot per round. Singular reference maps and singular blocks contribute zero.
    The two components are one joint solve, so one row per face. Each round
    scales both components' multiplier changes by the reciprocal of the
    largest number of active faces with a response at any of the face's
    nodes, then updates the multipliers and moves the nodes by that same
    change: a plain sum over-shoots by up to a node's face count, a divergent
    iteration on a triangle mesh, while the scaled change keeps multipliers
    and motion consistent, so a compliant face settles at its compliance.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu':
        raise ValueError('expected integer triangle triples')
    if np.any(triangles < 0) or np.any(triangles >= position.shape[1]):
        raise ValueError('particle index out of range')
    shape = (len(position), len(triangles))
    if constraint_valid.shape != shape or constraint_valid.dtype != np.bool_:
        raise ValueError('expected boolean face validity')
    if reference.shape != shape + (3, 2) or compliance.shape != shape + (2,):
        raise ValueError('expected three local coordinates and two compliances per face')
    if reference.dtype != position.dtype or compliance.dtype != position.dtype:
        raise TypeError('face data must match particle precision')
    active = constraint_valid & valid[:, triangles].all(axis=-1)
    enabled = compliance[active]
    if not np.isfinite(reference[active]).all() or not np.isfinite(enabled).all() or np.any(enabled < 0):
        raise ValueError('active faces require finite coordinates and finite nonnegative compliance')

    inverse = _material_inverse(np.where(active[..., None, None], reference, 0))
    weights = np.where(valid, inv_mass, 0)[:, triangles]
    alpha = np.where(active[..., None], compliance, 0) / (dt * dt)
    multiplier = np.zeros_like(compliance)
    projected = prediction.predicted_position.copy()
    for _ in range(iterations):
        residual, gradients = _conformal_gradients(projected[:, triangles], inverse)
        delta = _joint_delta(residual, gradients, weights, alpha, multiplier)
        diagonal = np.sum(weights[..., None, :] * np.sum(gradients**2, axis=-1), axis=-1)
        solved = active & (diagonal > 0).any(axis=-1)
        count = np.zeros(projected.shape[:-1], projected.dtype)
        np.add.at(count, (slice(None), triangles), np.broadcast_to(solved[..., None], solved.shape + (3,)))
        delta *= pbd_row_scale(count[:, triangles], projected.dtype)[..., None]
        multiplier += delta
        corrections = weights[..., None] * np.sum(delta[..., None, None] * gradients, axis=-3)
        total = np.zeros_like(projected)
        np.add.at(total, (slice(None), triangles), corrections)
        np.add(projected, total, out=projected, where=total != 0)
    recovered = pbd_velocity_recovery(dt, prediction.original_position, projected, inv_mass, valid)
    return ConformalStep(prediction.predicted_position, projected, recovered, multiplier)
