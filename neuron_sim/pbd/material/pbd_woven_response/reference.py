"""Coupled warp and weft stretch projection on triangular UV charts."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.material.pbd_surface_fiber.reference import _fiber_coefficients, _fiber_gradients
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class WovenResponseStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    branch: np.ndarray
    stretch: np.ndarray


def _woven_increment(stretch, gradients, weights, multiplier, tension, compression, cross):
    diagonal = np.where(stretch >= 1, tension, compression)
    response = np.sum(weights[..., None, :] * np.sum(gradients**2, axis=-1), axis=-1)
    enabled = response > 0
    paired = enabled.all(axis=-1)
    coupling = np.where(paired, cross, 0)
    dots = np.sum(gradients[..., 0, :, :] * gradients[..., 1, :, :], axis=-1)
    off = coupling + np.sum(weights * dots, axis=-1)
    rhs = 1 - stretch - diagonal * multiplier - coupling[..., None] * multiplier[..., ::-1]
    main = np.where(enabled, response + diagonal, 1)
    product = main[..., 0] * main[..., 1]
    determinant = product - off * off
    solvable = determinant > 16 * np.finfo(main.dtype).eps * product
    active = enabled & solvable[..., None]
    numerator = main[..., ::-1] * rhs - off[..., None] * rhs[..., ::-1]
    delta = np.zeros_like(multiplier)
    np.divide(numerator, determinant[..., None], out=delta, where=active)
    branch = np.where(active, np.where(stretch >= 1, 1, -1), 0).astype(np.int8)
    return delta, branch


def pbd_woven_response(timestep, position, velocity, acceleration, inv_mass, material, direction,
                       tension_compliance, compression_compliance, cross_compliance, triangles,
                       valid, constraint_valid, iterations, direction_valid=None) -> WovenResponseStep:
    """Project both stretch ratios towards one, accumulating signed XPBD multipliers.

    Shared (F,3) triangles index (E,P,3) vectors. UV charts are (E,F,3,2),
    with two (E,F,2,2) direction rows. Each axis has (E,F,2) tension and
    compression data and optional enable bits. One (E,F) cross term serves
    both off-diagonals. Branch records the last solve (+1 tension including
    equality, -1 compression, 0 unused); stretch samples the final positions.
    The two axes of a face are one joint solve; each Jacobi round scales both
    axes' multiplier changes by the reciprocal of the largest number of faces
    with a solved axis at any of the face's nodes, then updates the
    multipliers and moves the nodes by that same change: a plain sum
    over-shoots by up to a node's face count, a divergent iteration on a
    triangle mesh, while the scaled change keeps multipliers and motion
    consistent, so a compliant face settles at its compliance.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if not all(np.isfinite(field[valid]).all() for field in (position, velocity, acceleration, inv_mass)):
        raise ValueError('expected finite particle data')
    if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu':
        raise ValueError('expected integer triangle triples')
    if np.any(triangles < 0) or np.any(triangles >= position.shape[1]):
        raise ValueError('particle index out of range')
    faces = (len(position), len(triangles))
    axes = faces + (2,)
    if constraint_valid.shape != faces or constraint_valid.dtype != bool:
        raise ValueError('expected boolean face validity')
    if (material.shape != faces + (3, 2) or direction.shape != axes + (2,)
            or tension_compliance.shape != axes or compression_compliance.shape != axes
            or cross_compliance.shape != faces):
        raise ValueError('expected per-face UVs, direction pairs and compliance data')
    fields = (material, direction, tension_compliance, compression_compliance, cross_compliance)
    if any(field.dtype != position.dtype for field in fields):
        raise TypeError('face data must match particle precision')
    active = constraint_valid & valid[:, triangles].all(axis=-1)
    enabled = np.broadcast_to(active[..., None], axes)
    if direction_valid is not None:
        if direction_valid.shape != axes or direction_valid.dtype != bool:
            raise ValueError('expected boolean direction validity')
        enabled = enabled & direction_valid
    if not np.isfinite(direction[enabled]).all():
        raise ValueError('expected finite material directions')
    enabled = enabled & (direction != 0).any(axis=-1)
    material = np.where(enabled.any(axis=-1)[..., None, None], material, 0)
    tension = np.where(enabled, tension_compliance, 0)
    compression = np.where(enabled, compression_compliance, 0)
    cross = np.where(enabled.all(axis=-1), cross_compliance, 0)
    if not all(np.isfinite(field).all() for field in (material, tension, compression, cross)):
        raise ValueError('expected finite active material data')
    minimum = np.minimum(tension, compression)
    largest = minimum.max(axis=-1)
    if (np.any(minimum < 0) or np.any(np.abs(cross) > largest)
            or np.any(cross / np.where(largest > 0, largest, 1) * cross > minimum.min(axis=-1))):
        raise ValueError('all tension/compression compliance blocks must be positive semidefinite')

    coefficients = _fiber_coefficients(material[..., None, :, :], np.where(enabled[..., None], direction, 0))
    weights = np.where(valid, inv_mass, 0)[:, triangles]
    scaled = (tension / (dt * dt), compression / (dt * dt), cross / (dt * dt))
    multiplier = np.zeros_like(tension)
    branch = np.zeros(axes, np.int8)
    projected = prediction.predicted_position.copy()
    for iteration in range(iterations + 1):
        stretch, gradients = _fiber_gradients(projected[:, triangles][..., None, :, :], coefficients)
        if iteration == iterations:
            break
        delta, branch = _woven_increment(stretch, gradients, weights, multiplier, *scaled)
        count = np.zeros(projected.shape[:-1], projected.dtype)
        solved = (branch != 0).any(axis=-1).astype(projected.dtype)
        np.add.at(count, (slice(None), triangles), np.broadcast_to(solved[..., None], solved.shape + (3,)))
        delta *= pbd_row_scale(count[:, triangles], projected.dtype)[..., None]
        multiplier += delta
        corrections = weights[..., None] * np.sum(gradients * delta[..., None, None], axis=-3)
        total = np.zeros_like(projected)
        np.add.at(total, (slice(None), triangles), corrections)
        np.add(projected, total, out=projected, where=total != 0)
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return WovenResponseStep(prediction.predicted_position, projected, recovered, multiplier, branch, stretch)
