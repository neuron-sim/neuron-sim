"""Batched tetrahedral fiber strain constraints."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm
from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class FiberStrainStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    stretch: np.ndarray
    gradient: np.ndarray
    multiplier: np.ndarray
    active: np.ndarray


def _coefficients(reference, tets, directions):
    vertices = reference[tets]
    first, second, third = np.moveaxis(vertices[:, 1:] - vertices[:, :1], 1, 0)
    adjugate = np.stack((np.cross(second, third), np.cross(third, first), np.cross(first, second)), axis=1)
    determinant = np.sum(first * adjugate[:, 0], axis=-1)
    lengths = norm(directions)
    unit = directions / np.where(lengths > 0, lengths, 1)[..., None]
    inverse = np.zeros_like(adjugate)
    np.divide(adjugate, determinant[:, None, None], out=inverse, where=determinant[:, None, None] != 0)
    tail = unit @ inverse.swapaxes(-1, -2)
    return np.concatenate((-tail.sum(axis=-1, keepdims=True), tail), axis=-1)


def _measure(position, tets, coefficients):
    vertices = position[:, tets]
    fiber = coefficients[..., 1:] @ (vertices[:, :, 1:] - vertices[:, :, :1])
    stretch = norm(fiber)
    unit = fiber / np.where(stretch > 0, stretch, 1)[..., None]
    return stretch, coefficients[..., None] * unit[..., None, :]


def run(timestep, position, velocity, acceleration, inv_mass, reference, tets, directions,
        compression, extension, compliance, valid, constraint_valid, iterations) -> FiberStrainStep:
    """Predict, project simultaneous fiber limits and recover velocities.

    Nodes (E,N,3) share reference (N,3), indices (T,4) and material axes
    (T,D,3), normalized internally. Mass inverses and valid are (E,N).
    Limits, compliance and constraint_valid are (E,T,D); allowed stretch
    is [1-compression, 1+extension]. Degenerate rest tets and zero axes
    measure zero. Stretch and its (E,T,D,4,3) gradient use final positions,
    even for disabled directions. Active means a nonzero accumulated impulse
    (positive for compression, negative for extension) after the last round.
    Each direction of a tet is its own scalar solve; each Jacobi round scales a
    direction's multiplier change by the reciprocal of the largest number of
    solved directions at any node of its tet, then updates the multiplier and
    moves the nodes by that same change: a plain sum over-shoots by up to a
    node's row count, a divergent iteration on a tet mesh, while the scaled
    change keeps multiplier and motion consistent, so a compliant direction
    settles at its compliance.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if reference.shape != position.shape[1:] or tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected reference (N,3) and integer tets (T,4)')
    if np.any(tets < 0) or np.any(tets >= len(reference)):
        raise ValueError('tetrahedron index out of range')
    if directions.ndim != 3 or directions.shape[::2] != (len(tets), 3):
        raise ValueError('expected material directions (T,D,3)')
    shape = (len(position), *directions.shape[:2])
    if constraint_valid.shape != shape or constraint_valid.dtype != np.bool_:
        raise ValueError('expected boolean constraint_valid (E,T,D)')
    enabled = constraint_valid & valid[:, tets].all(axis=-1)[..., None]
    if any(field.dtype != position.dtype for field in (reference, directions, compression, extension, compliance)):
        raise TypeError('fiber data must match particle precision')
    if not (np.isfinite(reference).all() and np.isfinite(directions).all() and np.isfinite(inv_mass[valid]).all()):
        raise ValueError('expected finite reference, directions and valid inverse masses')
    for field in (compression, extension, compliance):
        if field.shape != shape or not np.all(np.isfinite(field[enabled]) & (field[enabled] >= 0)):
            raise ValueError('expected finite nonnegative enabled parameters (E,T,D)')
    if np.any(compression[enabled] > 1):
        raise ValueError('compression cannot exceed one')

    coefficients = _coefficients(reference, tets, directions)
    weights = np.where(valid, inv_mass, 0)[:, tets][:, :, None, :]
    lower = 1 - np.where(enabled, compression, 0)
    upper = 1 + np.where(enabled, extension, 0)
    alpha = np.where(enabled, compliance, 0) / (dt * dt)
    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(compliance)
    stretch, gradient = _measure(projected, tets, coefficients)
    for _ in range(iterations):
        weighted = weights[..., None] * gradient
        response = np.sum(weighted * gradient, axis=(-2, -1))
        solve = enabled & (response > 0)
        free = stretch - response * multiplier
        updated = np.zeros_like(multiplier)
        np.divide(np.clip(free, lower, upper) - free, response + alpha, out=updated, where=solve)
        count = np.zeros(projected.shape[:-1], projected.dtype)
        np.add.at(count, (slice(None), tets), np.broadcast_to(solve.sum(axis=2, dtype=projected.dtype)[..., None],
                                                               (*solve.shape[:2], 4)))
        delta = (updated - multiplier) * pbd_row_scale(count[:, tets], projected.dtype)[..., None]
        correction = weighted * delta[..., None, None]
        multiplier = multiplier + delta
        total = np.zeros_like(projected)
        np.add.at(total, (slice(None), tets), correction.sum(axis=2))
        np.add(projected, total, out=projected, where=total != 0)
        stretch, gradient = _measure(projected, tets, coefficients)
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return FiberStrainStep(prediction.predicted_position, projected, recovered, stretch, gradient,
                           multiplier, multiplier != 0)
