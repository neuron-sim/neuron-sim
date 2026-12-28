"""Tension-only compliant fibers sampled in triangular material charts."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm
from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_shear.reference import _material_inverse
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class SurfaceFiberStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    stretch: np.ndarray


def _fiber_coefficients(material, direction):
    """Barycentric derivatives along the unit material direction."""
    length = np.hypot(direction[..., 0], direction[..., 1])
    unit = direction / np.where(length > 0, length, 1)[..., None]
    edges = (unit[..., None, :] @ _material_inverse(material))[..., 0, :]
    return np.concatenate((-edges.sum(axis=-1, keepdims=True), edges), axis=-1)


def _fiber_gradients(points, coefficients):
    edges = points[..., 1:, :] - points[..., :1, :]
    tangent = np.sum(coefficients[..., 1:, None] * edges, axis=-2)
    stretch = norm(tangent)
    unit = tangent / np.where(stretch > 0, stretch, 1)[..., None]
    return stretch, coefficients[..., :, None] * unit[..., None, :]


def pbd_surface_fiber(timestep, position, velocity, acceleration, inv_mass, material, direction,
                      compliance, triangles, valid, constraint_valid, iterations) -> SurfaceFiberStep:
    """Limit stretch to one with a nonnegative accumulated tension per face.

    Particle vectors are (E,P,3); acceleration is already mass-scaled. Shared
    (F,3) triangles index the rows of (E,F,3,2) UV charts in local order.
    Directions (E,F,2) may change each step. Compliance and enable bits are
    (E,F). Disabled, padded, singular or directionless faces report zero stretch.
    A face is solved when it has a positive response and a nonzero fiber,
    slack or taut. Each Jacobi round scales a face's multiplier change by the
    reciprocal of the largest number of solved faces at any of its nodes, then
    updates the multiplier and moves the nodes by that same change: a plain
    sum over-shoots by up to a node's face count, a divergent iteration on a
    mesh, while the scaled change keeps multiplier and motion consistent, so a
    compliant fiber settles at its compliance.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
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
    if constraint_valid.shape != shape or constraint_valid.dtype != bool:
        raise ValueError('expected boolean face validity')
    if material.shape != shape + (3, 2) or direction.shape != shape + (2,) or compliance.shape != shape:
        raise ValueError('expected per-face UVs, directions and compliance')
    if any(field.dtype != position.dtype for field in (material, direction, compliance)):
        raise TypeError('face data must match particle precision')
    active = constraint_valid & valid[:, triangles].all(axis=-1)
    if (not all(np.isfinite(field[active]).all() for field in (material, direction, compliance))
            or np.any(compliance[active] < 0) or not np.isfinite(inv_mass[valid]).all()):
        raise ValueError('expected finite active data and nonnegative compliance')

    coefficients = _fiber_coefficients(np.where(active[..., None, None], material, 0),
                                       np.where(active[..., None], direction, 0))
    weights = np.where(valid, inv_mass, 0)[:, triangles]
    response = np.sum(weights * coefficients**2, axis=-1)
    alpha = np.where(active, compliance, 0) / (dt * dt)
    multiplier = np.zeros_like(compliance)
    projected = prediction.predicted_position.copy()
    for iteration in range(iterations + 1):
        stretch, gradients = _fiber_gradients(projected[:, triangles], coefficients)
        if iteration == iterations:
            break
        delta = np.zeros_like(multiplier)
        np.divide(stretch - 1 - alpha * multiplier, response + alpha, out=delta, where=response > 0)
        updated = np.where(stretch > 0, np.maximum(0, multiplier + delta), 0)
        solved = (response > 0) & (stretch > 0)
        count = np.zeros(projected.shape[:-1], projected.dtype)
        np.add.at(count, (slice(None), triangles), np.broadcast_to(solved[..., None], solved.shape + (3,)))
        change = (multiplier - updated) * pbd_row_scale(count[:, triangles], projected.dtype)
        corrections = (change[..., None] * weights)[..., None] * gradients
        multiplier = multiplier - change
        total = np.zeros_like(projected)
        np.add.at(total, (slice(None), triangles), corrections)
        np.add(projected, total, out=projected, where=total != 0)
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return SurfaceFiberStep(prediction.predicted_position, projected, recovered, multiplier, stretch)
