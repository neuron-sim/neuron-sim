"""Batched PBD step for unsigned triangle area constraints."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class AreaStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


def _area_gradients(points):
    """Return unsigned areas and vertex gradients for (..., 3, 3) triangles."""
    first, second, third = np.moveaxis(points, -2, 0)
    normal = np.cross(second - first, third - first)
    length = np.linalg.norm(normal, axis=-1)
    unit = np.zeros_like(normal)
    np.divide(normal, length[..., None], out=unit, where=length[..., None] > 0)
    opposite = np.stack((second - third, third - first, first - second), axis=-2)
    return length / 2, np.cross(opposite, unit[..., None, :]) / 2


def pbd_area_step(timestep, position, velocity, acceleration, inv_mass, rest_area,
                  triangles, valid, constraint_valid, iterations) -> AreaStep:
    """Advance (E, P, 3) nodes with per-node acceleration and shared (F, 3) indices.

    Rest areas and face enable bits are (E, F). Disabled faces, faces touching
    padding, zero-area faces and zero weighted responses contribute nothing,
    even next to a NaN node; fixed and padding nodes never move. Each Jacobi round scales a face's step by the reciprocal of the
    largest number of solved faces at any of its corners and moves the nodes by the sum of the scaled
    corrections: a plain sum over-shoots by up to a node's face count, a divergent iteration on a triangle mesh,
    and one scale per face keeps the face's correction momentum-balanced. With zero rounds, velocity is recovered
    directly from the free prediction.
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
    if rest_area.shape != shape or constraint_valid.shape != shape or constraint_valid.dtype != np.bool_:
        raise ValueError('expected per-face rest areas and boolean validity')
    if rest_area.dtype != position.dtype:
        raise TypeError('rest areas must match particle precision')
    active = constraint_valid & valid[:, triangles].all(axis=-1)
    if np.any(active & (~np.isfinite(rest_area) | (rest_area < 0))):
        raise ValueError('active faces require finite nonnegative rest areas')

    weights = np.where(valid, inv_mass, 0)[:, triangles]
    movable = (weights > 0)[..., None]
    projected = prediction.predicted_position.copy()
    for _ in range(iterations):
        area, gradients = _area_gradients(projected[:, triangles])
        response = np.sum(weights * np.sum(gradients**2, axis=-1), axis=-1)
        scale = np.zeros_like(area)
        solved = active & (response > 0)
        np.divide(rest_area - area, response, out=scale, where=solved)
        count = np.zeros(projected.shape[:-1], projected.dtype)
        np.add.at(count, (slice(None), triangles), np.broadcast_to(solved[..., None], solved.shape + (3,)))
        scale *= pbd_row_scale(count[:, triangles], scale.dtype)
        corrections = (scale[..., None] * weights)[..., None] * gradients
        # Unsolved faces and fixed or padding nodes add 0 * gradient: leave them out, so a NaN node
        # cannot reach them.
        corrections = np.where(solved[..., None, None] & movable, corrections, 0)
        total = np.zeros_like(projected)
        np.add.at(total, (slice(None), triangles), corrections)
        projected += total
    velocity = pbd_velocity_recovery(dt, prediction.original_position, projected, inv_mass, valid)
    return AreaStep(prediction.predicted_position, projected, velocity)
