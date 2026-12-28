"""Compliant in-plane shear of triangular material patches."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm
from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class ShearStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray


def _material_inverse(material):
    """Invert the two rows of UV edge displacements, or return zero for singular UVs."""
    first, second = np.moveaxis(material[..., 1:, :] - material[..., :1, :], -2, 0)
    determinant = first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]
    adjugate = np.stack((second[..., 1], -first[..., 1], -second[..., 0], first[..., 0]), axis=-1)
    inverse = np.zeros_like(adjugate)
    np.divide(adjugate, determinant[..., None], out=inverse, where=determinant[..., None] != 0)
    return inverse.reshape(determinant.shape + (2, 2))


def _shear_gradients(points, inverse):
    """Return the material direction cosine and its three spatial derivatives."""
    directions = inverse @ (points[..., 1:, :] - points[..., :1, :])
    lengths = norm(directions)
    usable = (lengths > 0).all(axis=-1)
    divisor = np.where(usable[..., None], lengths, 1)[..., None]
    unit = directions / divisor
    first, second = np.moveaxis(unit, -2, 0)
    cosine = np.sum(first * second, axis=-1)
    normal = np.cross(directions[..., 0, :], directions[..., 1, :])
    normal = normal / divisor[..., 0, :] / divisor[..., 1, :]
    derivatives = np.stack((np.cross(normal, first), np.cross(second, normal)), axis=-2) / divisor
    edges = inverse.swapaxes(-2, -1) @ derivatives
    gradients = np.concatenate((-edges.sum(axis=-2, keepdims=True), edges), axis=-2)
    return cosine, gradients


def pbd_shear(timestep, position, velocity, acceleration, inv_mass, material, compliance,
              triangles, valid, constraint_valid, iterations) -> ShearStep:
    """Project (E,P,3) particles toward orthogonal material directions.

    Shared (F,3) indices correspond to (E,F,3,2) material coordinates.
    Compliance and enable bits are (E,F). Multipliers start at zero each
    step. Each round scales a face's multiplier change by the reciprocal of
    the largest number of faces with a response at any of its nodes, then
    updates the multiplier and moves the nodes by that same change: a plain
    sum over-shoots by up to a node's face count, a divergent iteration on a
    triangle mesh, while the scaled change keeps multiplier and motion
    consistent, so a compliant face settles at its compliance.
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
    if material.shape != shape + (3, 2) or compliance.shape != shape:
        raise ValueError('expected per-face material coordinates and compliance')
    if material.dtype != position.dtype or compliance.dtype != position.dtype:
        raise TypeError('face data must match particle precision')
    active = constraint_valid & valid[:, triangles].all(axis=-1)
    if not np.isfinite(material[active]).all() or np.any(active & (~np.isfinite(compliance) | (compliance < 0))):
        raise ValueError('active faces require finite coordinates and finite nonnegative compliance')

    inverse = _material_inverse(np.where(active[..., None, None], material, 0))
    weights = np.where(valid, inv_mass, 0)[:, triangles]
    alpha = np.where(active, compliance, 0) / (dt * dt)
    multiplier = np.zeros_like(compliance)
    projected = prediction.predicted_position.copy()
    for _ in range(iterations):
        cosine, gradients = _shear_gradients(projected[:, triangles], inverse)
        response = np.sum(weights * np.sum(gradients**2, axis=-1), axis=-1)
        delta = np.zeros_like(multiplier)
        np.divide(-(cosine + alpha * multiplier), response + alpha, out=delta, where=response > 0)
        count = np.zeros(projected.shape[:-1], projected.dtype)
        np.add.at(count, (slice(None), triangles), np.broadcast_to((response > 0)[..., None], response.shape + (3,)))
        delta *= pbd_row_scale(count[:, triangles], delta.dtype)
        multiplier += delta
        corrections = (delta[..., None] * weights)[..., None] * gradients
        total = np.zeros_like(projected)
        np.add.at(total, (slice(None), triangles), corrections)
        np.add(projected, total, out=projected, where=total != 0)
    recovered = pbd_velocity_recovery(dt, prediction.original_position, projected, inv_mass, valid)
    return ShearStep(prediction.predicted_position, projected, recovered, multiplier)
