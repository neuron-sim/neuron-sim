"""Jacobi projection of three-particle PBD cosine constraints, each row scaled by its nodes' row count."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class AngleStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


def _angle_gradients(points):
    """Return cosine, its three gradients and a nonzero-edge mask, vertex second."""
    first, vertex, last = np.moveaxis(points, -2, 0)
    left, right = first - vertex, last - vertex
    length_left = np.hypot.reduce(left, axis=-1, keepdims=True)
    length_right = np.hypot.reduce(right, axis=-1, keepdims=True)
    nonzero = (length_left > 0) & (length_right > 0)
    length_left = np.where(nonzero, length_left, 1)
    length_right = np.where(nonzero, length_right, 1)
    unit_left, unit_right = left / length_left, right / length_right
    cosine = np.sum(unit_left * unit_right, axis=-1)
    normal = np.cross(left, right) / length_left / length_right
    grad_left = np.cross(normal, unit_left) / length_left
    grad_right = np.cross(unit_right, normal) / length_right
    gradients = np.stack((grad_left, -(grad_left + grad_right), grad_right), axis=-2)
    return cosine, gradients, nonzero[..., 0]


def pbd_angle_step(timestep, position, velocity, acceleration, inv_mass, rest_cosine,
                   endpoints, valid, constraint_valid, iterations) -> AngleStep:
    """Predict (E, P, 3) positions, project the triples synchronously and recover velocity.

    Each shared (C, 3) index triple has its vertex in the middle. Targets and
    constraint masks are (E, C); masses are inverse and acceleration is already
    mass-scaled. Disabled triples, invalid particles, zero edges and zero
    weighted gradient norms give no correction. Each Jacobi round scales a
    triple's step by the reciprocal of the largest number of solved triples at
    any of its nodes and moves the nodes by the sum of the scaled corrections: a
    plain sum over-shoots by up to a node's triple count, a divergent iteration
    on a mesh, and one scale per triple keeps its correction momentum-balanced. Fixed particles stay put,
    padding outputs zero, and zero rounds recover from the prediction alone.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if endpoints.ndim != 2 or endpoints.shape[1] != 3 or endpoints.dtype.kind not in 'iu':
        raise ValueError('expected integer particle triples')
    if np.any(endpoints < 0) or np.any(endpoints >= position.shape[1]):
        raise ValueError('particle index out of range')
    shape = (len(position), len(endpoints))
    if rest_cosine.shape != shape or constraint_valid.shape != shape or constraint_valid.dtype != np.bool_:
        raise ValueError('expected per-constraint cosines and boolean validity')
    if rest_cosine.dtype != position.dtype:
        raise TypeError('rest cosines must match particle precision')

    env, slot = np.nonzero(constraint_valid & valid[:, endpoints].all(axis=-1))
    target = rest_cosine[env, slot]
    if not np.all(np.abs(target) <= 1):
        raise ValueError('active rest cosines must be in [-1, 1]')
    nodes = env[:, None], endpoints[slot]
    weights = inv_mass[nodes]
    movable = (weights > 0)[..., None]
    projected = prediction.predicted_position.copy()
    for _ in range(iterations):
        cosine, gradients, nonzero = _angle_gradients(projected[nodes])
        denominator = np.sum(weights * np.sum(gradients**2, axis=-1), axis=-1)
        scale = np.zeros_like(cosine)
        solved = nonzero & (denominator > 0)
        np.divide(target - cosine, denominator, out=scale, where=solved)
        count = np.zeros(projected.shape[:-1], projected.dtype)
        np.add.at(count, nodes, np.broadcast_to(solved[:, None], solved.shape + (3,)))
        scale *= pbd_row_scale(count[nodes], scale.dtype)
        corrections = (scale[:, None] * weights)[..., None] * gradients
        # A fixed node's term and an unsolved row's terms are 0 * gradient: leave them out, so a NaN
        # neighbour moves neither a fixed node nor a dynamic one (the kernel zeroes the same terms).
        corrections = np.where(solved[:, None, None] & movable, corrections, 0)
        total = np.zeros_like(projected)
        np.add.at(total, nodes, corrections)
        projected += total
    recovered = pbd_velocity_recovery(dt, prediction.original_position, projected, inv_mass, valid)
    return AngleStep(prediction.predicted_position, projected, recovered)
