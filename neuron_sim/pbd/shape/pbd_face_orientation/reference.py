"""Unilateral compliant bounds on projected, oriented triangle areas."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm
from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class FaceOrientationStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    reaction: np.ndarray


def _signed_area_gradients(points, unit_normal):
    """Signed projected area and three gradients at fixed reference direction."""
    first, second, third = np.moveaxis(points, -2, 0)
    area = np.sum(np.cross(second - first, third - first) * unit_normal, axis=-1) / 2
    opposite = np.stack((second - third, third - first, first - second), axis=-2)
    return area, np.cross(opposite, unit_normal[..., None, :]) / 2


def pbd_face_orientation(timestep, position, velocity, acceleration, inv_mass, reference_normal,
                         min_area, compliance, triangles, valid, constraint_valid, iterations) -> FaceOrientationStep:
    """Enforce signed area >= min_area on shared (F,3) triangles of (E,P,3) nodes.

    The caller supplies moving (E,F,3) normals each step. Directions are held
    constant during Jacobi rounds; zero normals disable projection. Bounds,
    compliance and enable bits are (E,F). Each round scales a face's multiplier
    change by the reciprocal of the largest number of enabled faces with a
    response at any of its nodes, binding or not, before the clamp at zero, then
    updates the multiplier, the reaction and the nodes by that same change: a
    plain sum over-shoots by up to a node's face count, a divergent iteration on
    a mesh, while the scaled change keeps multiplier and motion consistent, so a
    compliant face settles at its compliance. Reaction is the support force balancing the accumulated
    constraint load at each fixed node.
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
    if reference_normal.shape != shape + (3,) or min_area.shape != shape or compliance.shape != shape:
        raise ValueError('expected per-face reference normals, bounds and compliance')
    if any(field.dtype != position.dtype for field in (reference_normal, min_area, compliance)):
        raise TypeError('face data must match particle precision')
    active = constraint_valid & valid[:, triangles].all(axis=-1)
    if (not np.isfinite(reference_normal[active]).all() or not np.isfinite(min_area[active]).all()
            or not np.isfinite(compliance[active]).all() or np.any(compliance[active] < 0)):
        raise ValueError('active faces require finite data and nonnegative compliance')

    normal = np.where(active[..., None], reference_normal, 0)
    length = norm(normal)
    unit = normal / np.where(length > 0, length, 1)[..., None]
    lower = np.where(active, min_area, 0)
    alpha = np.where(active, compliance, 0) / (dt * dt)
    weights = np.where(valid, inv_mass, 0)
    face_weights = weights[:, triangles]
    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(compliance)
    reaction = np.zeros_like(position)
    for _ in range(iterations):
        area, gradients = _signed_area_gradients(projected[:, triangles], unit)
        response = np.sum(face_weights * np.sum(gradients**2, axis=-1), axis=-1)
        delta = np.zeros_like(multiplier)
        np.divide(lower - area - alpha * multiplier, response + alpha, out=delta, where=response > 0)
        count = np.zeros(weights.shape, position.dtype)
        np.add.at(count, (slice(None), triangles), np.broadcast_to((response > 0)[..., None], response.shape + (3,)))
        delta *= pbd_row_scale(count[:, triangles], delta.dtype)
        delta = np.maximum(delta, -multiplier)
        multiplier += delta
        load = np.zeros_like(position)
        np.add.at(load, (slice(None), triangles), delta[..., None, None] * gradients)
        change = weights[..., None] * load
        np.add(projected, change, out=projected, where=change != 0)
        reaction[prediction.fixed] -= load[prediction.fixed]
    recovered = pbd_velocity_recovery(dt, prediction.original_position, projected, inv_mass, valid)
    return FaceOrientationStep(prediction.predicted_position, projected, recovered, multiplier, reaction / (dt * dt))
