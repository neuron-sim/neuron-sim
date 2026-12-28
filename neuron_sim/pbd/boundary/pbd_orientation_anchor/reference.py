"""Distributed XPBD swing anchors on oriented material triangles."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class OrientationAnchor(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    correction: np.ndarray
    reaction_torque: np.ndarray


def _swing(points, weights, target):
    """Return material normal, swing angle and its nodal derivatives."""
    edges = weights[..., 1:, :] - weights[..., :1, :]
    first, second = np.moveaxis(edges @ (points - points[..., :1, :]), -2, 0)
    cross = np.cross(first, second)
    area = np.linalg.norm(cross, axis=-1)
    lengths = np.linalg.norm(first, axis=-1), np.linalg.norm(second, axis=-1)
    eps = np.finfo(points.dtype).eps
    regular = area > eps * lengths[0] * lengths[1]
    divisor = np.where(regular, area, 1)[..., None]
    axis = np.where(regular[..., None], cross / divisor, 0)
    swing = np.cross(axis, target)
    sine = np.linalg.norm(swing, axis=-1)
    cosine = np.sum(axis * target, axis=-1)
    reverse = regular & (sine <= eps) & (cosine < 0)
    tangent = np.where((lengths[0] >= lengths[1])[..., None], first, second)
    swing = np.where(reverse[..., None], tangent, swing)
    norm = np.linalg.norm(swing, axis=-1)
    turn = swing / np.where(norm > 0, norm, 1)[..., None]
    active = regular & ((sine > eps) | reverse)
    angle = np.where(active, np.arctan2(sine, cosine), 0)
    dual = np.stack((np.sum(second * turn, axis=-1), -np.sum(first * turn, axis=-1)), axis=-1)
    scale = np.sum(edges * dual[..., None], axis=-2) / divisor
    gradient = np.where(active[..., None, None], scale[..., None] * axis[..., None, :], 0)
    return axis, angle, gradient


def pbd_orientation_anchor(timestep, position, velocity, acceleration, inv_mass, nodes, weights,
                           target_axis, compliance, valid, constraint_valid, iterations) -> OrientationAnchor:
    """Align a material normal, leaving translation and axial twist free.

    Shared nodes (C,N) and barycentric weights (E,C,3,N) define three ordered
    material points. Target directions (E,C,3) need not be normalized. Each
    round scales a group's multiplier change by the reciprocal of the largest
    count of solved groups at any of its nodes, then updates the multiplier,
    the per-group correction and the reaction and moves the nodes by the sum
    of that same change (a plain sum over-shoots by up to a node's group count,
    a divergent iteration on a mesh; one scale per group keeps multiplier and
    motion consistent, so compliance keeps its meaning). Reaction is on
    the target, including the loads supported by fixed nodes, evaluated before
    each projection.
    At antipodes turn about the longer outgoing edge (first on ties).
    """
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    predicted = prediction.predicted_position
    if (nodes.ndim != 2 or nodes.shape[1] < 3 or nodes.dtype.kind not in 'iu'
            or np.any(nodes < 0) or np.any(nodes >= position.shape[1])):
        raise ValueError('expected in-range particle indices')
    shape = (len(position), len(nodes))
    if (weights.shape != (*shape, 3, nodes.shape[1]) or target_axis.shape != (*shape, 3)
            or compliance.shape != shape or constraint_valid.shape != shape or constraint_valid.dtype != np.bool_):
        raise ValueError('expected per-anchor data and boolean validity')
    if any(field.dtype != dtype for field in (weights, target_axis, compliance)):
        raise TypeError('anchor and particle precision must match')
    rows = np.nonzero(constraint_valid & valid[:, nodes].all(axis=-1))
    indices = nodes[rows[1]]
    if np.any(np.diff(np.sort(indices, axis=-1), axis=-1) == 0):
        raise ValueError('active groups require distinct nodes')
    slots = rows[0][:, None], indices
    bary = weights[rows]
    if (not np.isfinite(bary).all() or np.any(bary < 0)
            or np.any(np.abs(bary.sum(axis=-1) - 1) > nodes.shape[1] * np.finfo(dtype).eps)):
        raise ValueError('expected nonnegative barycentric weights summing to one')
    target = target_axis[rows]
    length = np.hypot.reduce(target, axis=-1)
    if not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError('expected finite nonzero target axes')
    target = target / length[:, None]
    if not np.isfinite(compliance[rows]).all() or np.any(compliance[rows] < 0):
        raise ValueError('expected finite nonnegative compliance')
    alpha = compliance[rows] / (dt * dt)
    mobility = inv_mass[slots]
    projected = predicted.copy()
    multiplier = np.zeros_like(compliance)
    correction = np.zeros((*shape, nodes.shape[1], 3), dtype=dtype)
    torque = np.zeros_like(target_axis)
    for _ in range(iterations):
        points = projected[slots]
        _, angle, gradient = _swing(points, bary, target)
        response = np.sum(mobility * np.sum(gradient * gradient, axis=-1), axis=-1)
        change = np.zeros_like(angle)
        solved = response > 0
        np.divide(-angle - alpha * multiplier[rows], response + alpha, out=change, where=solved)
        count = np.zeros(projected.shape[:-1], dtype)
        np.add.at(count, slots, np.broadcast_to(solved[:, None], indices.shape))
        change *= pbd_row_scale(count[slots], dtype)
        multiplier[rows] += change
        impulse = gradient * change[:, None, None]
        torque[rows] -= np.cross(points - points[:, :1], impulse).sum(axis=1)
        delta = mobility[..., None] * impulse
        correction[rows] += delta
        total = np.zeros_like(projected)
        np.add.at(total, slots, delta)
        projected[prediction.dynamic] += total[prediction.dynamic]
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return OrientationAnchor(predicted, projected, recovered, multiplier, correction, torque / (dt * dt))
