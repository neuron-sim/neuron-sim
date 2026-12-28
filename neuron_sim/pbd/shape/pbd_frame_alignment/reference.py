"""Joint PBD alignment of two directed material axes."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class FrameAlignment(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    frame: np.ndarray
    error: np.ndarray
    gradient: np.ndarray
    correction: np.ndarray


def _material_frame(points, weights):
    """Return row axes and nodal gradients of local roll, pitch and yaw."""
    coefficients = weights[:, 1:] - weights[:, :1]
    edges = coefficients @ (points - points[:, :1])
    first, second = edges[:, 0], edges[:, 1]
    length = np.linalg.norm(first, axis=-1, keepdims=True)
    primary = first / np.where(length > 0, length, 1)
    cross = np.cross(primary, second)
    height = np.linalg.norm(cross, axis=-1, keepdims=True)
    regular = height > 8 * np.finfo(points.dtype).eps * np.linalg.norm(second, axis=-1, keepdims=True)
    normal = cross / np.where(regular, height, 1)
    secondary = np.cross(normal, primary)
    frame = np.stack((primary, secondary, normal), axis=1)
    frame = np.where(regular[..., None], frame, 0)

    along = np.sum(primary * second, axis=-1, keepdims=True)
    slope = coefficients[:, 0] / np.where(length > 0, length, 1)
    tilt = (coefficients[:, 1] - along * slope) / np.where(regular, height, 1)
    spin = np.stack((tilt[..., None] * normal[:, None], -slope[..., None] * normal[:, None],
                     slope[..., None] * secondary[:, None]), axis=1)
    spin = np.where(regular[:, :, None, None], spin, 0)
    return frame, spin, regular[:, 0]


def _rotation_error(frame, target, locked):
    """Shortest rotation in material coordinates; a single axis leaves twist free."""
    local = target @ frame.transpose(0, 2, 1)
    first, second = local[:, 0], local[:, 1]
    third = np.cross(first, second)
    both = locked.all(axis=1)
    turn = np.stack((second[:, 2] - third[:, 1], third[:, 0] - first[:, 2],
                     first[:, 1] - second[:, 0]), axis=1) * .5
    cosine = (first[:, 0] + second[:, 1] + third[:, 2] - 1) * .5
    for axis in range(2):
        single = locked[:, axis] & ~both
        turn[single] = np.cross(np.eye(3, dtype=frame.dtype)[axis], local[single, axis])
        cosine[single] = local[single, axis, axis]
    sine = np.linalg.norm(turn, axis=1)
    small = sine <= 8 * np.finfo(frame.dtype).eps
    turn[small] = 0
    reverse = small & (cosine < 0)
    single_reverse = reverse & ~both
    turn[single_reverse, :2] = locked[single_reverse, ::-1]
    half = reverse & both
    if np.any(half):
        symmetric = np.stack((first[half], second[half], third[half]), axis=1) + np.eye(3, dtype=frame.dtype)
        pivot = np.argmax(symmetric.diagonal(axis1=1, axis2=2), axis=1)
        turn[half] = symmetric[np.arange(len(pivot)), pivot]
    norm = np.linalg.norm(turn, axis=1)
    return turn * (np.arctan2(sine, cosine) / np.where(norm > 0, norm, 1))[:, None]


def pbd_frame_alignment(timestep, position, velocity, acceleration, inv_mass, nodes, weights,
                        target_frame, locked, valid, constraint_valid, iterations) -> FrameAlignment:
    """Align weighted triangles with orthonormal target rows (E,C,2,3).

    Nodes (C,N) index distinct particles per group. Weights (E,C,3,N)
    define origin and two endpoints. Locked (E,C,2) selects directions.
    Each round solves the mobile angular Jacobian in the mass metric per
    group, scales the group's displacement by the reciprocal of the largest
    number of solved groups at any of its nodes, then moves every node by the
    sum of its groups' scaled displacements: a plain sum over-shoots by up to a
    node's group count, a divergent iteration on a mesh, while one scale per
    group keeps each group's displacement a rotation step (its momentum
    balance). A group is solved when it is enabled and regular with a nonzero
    mobile Jacobian, aligned or not; each of its nodes counts it once.
    Collinear frames are inactive.
    Directions hold no lengths. On their own (no stretch rows) the
    projection's own drift and the initial error's recovered velocity move
    nodes freely, and an edge can shrink through zero, where its direction
    is undefined: a free 10 x 10 sheet with every other triangle aligned
    collapsed an edge to 0.4 % of its rest length in 26 steps and then blew
    up. That is the missing length stiffness, not the projection; add
    distance rows.
    Final frame rows are primary, secondary and normal. Error is locked
    axis minus target, gradient (E,C,2,3,N,3) its nodal derivative.
    Correction (E,C,N,3) accumulates the group's applied (scaled) displacement.
    A group whose positions are not finite gets no displacement.
    """
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive timestep')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if (nodes.ndim != 2 or nodes.shape[1] < 3 or nodes.dtype.kind not in 'iu'
            or np.any(nodes < 0) or np.any(nodes >= position.shape[1])):
        raise ValueError('expected in-range node groups')
    shape = (len(position), len(nodes))
    width = nodes.shape[1]
    if (weights.shape != (*shape, 3, width) or target_frame.shape != (*shape, 2, 3)
            or locked.shape != (*shape, 2) or constraint_valid.shape != shape
            or locked.dtype != np.bool_ or constraint_valid.dtype != np.bool_):
        raise ValueError('expected per-group weights, target axes and boolean masks')
    if weights.dtype != dtype or target_frame.dtype != dtype:
        raise TypeError('expected matching particle and frame precision')
    rows = np.nonzero(constraint_valid & valid[:, nodes].all(axis=-1) & locked.any(axis=-1))
    indices = nodes[rows[1]]
    if np.any(np.diff(np.sort(indices, axis=1), axis=1) == 0):
        raise ValueError('expected distinct nodes within each group')
    bary = weights[rows]
    eps = np.finfo(dtype).eps
    if (not np.isfinite(bary).all() or np.any(bary < 0)
            or np.any(np.abs(bary.sum(axis=-1) - 1) > width * eps)):
        raise ValueError('expected nonnegative barycentric weights summing to one')
    mask = locked[rows]
    target = np.where(mask[..., None], target_frame[rows], 0)
    gram = target @ target.transpose(0, 2, 1)
    if not np.isfinite(gram).all() or np.any(np.abs(gram - np.eye(2, dtype=dtype) * mask[..., None]) > 16 * eps):
        raise ValueError('expected orthonormal locked target rows')

    slots = rows[0][:, None], indices
    root = np.sqrt(inv_mass[slots])[..., None]
    active = np.column_stack((mask[:, 1], mask[:, 0], mask.any(axis=1)))
    # A regular group's Jacobian is nonzero exactly when a mobile node has a nonzero first-edge coefficient (pitch
    # and yaw) or, with the second axis locked, a nonzero second-edge coefficient (roll).
    coefficients = bary[:, 1:] - bary[:, :1]
    reach = ((inv_mass[slots] > 0) & ((coefficients[:, 0] != 0)
                                      | (mask[:, 1:] & (coefficients[:, 1] != 0)))).any(axis=1)
    projected = prediction.predicted_position.copy()
    correction = np.zeros((*shape, width, 3), dtype=dtype)
    for _ in range(iterations):
        axes, spin, regular = _material_frame(projected[slots], bary)
        rotation = _rotation_error(axes, target, mask)
        jacobian = np.where(active[..., None, None], spin, 0) * root[:, None]
        # A group whose frame or error is not finite gets no displacement; the other rows are unaffected.
        bad = ~np.isfinite(jacobian).all(axis=(1, 2, 3)) | ~np.isfinite(rotation).all(axis=1)
        jacobian = np.where(bad[:, None, None, None], 0, jacobian)
        rotation = np.where(bad[:, None], 0, rotation)
        inverse = np.linalg.pinv(jacobian.reshape(len(indices), 3, width * 3), rtol=None)
        delta = root * (inverse @ rotation[..., None]).reshape(len(indices), width, 3)
        solved = regular & reach & ~bad
        count = np.zeros(projected.shape[:-1], dtype)
        np.add.at(count, slots, np.broadcast_to(solved[:, None], indices.shape).astype(dtype))
        delta *= pbd_row_scale(count[slots], dtype)[:, None, None]
        correction[rows] += delta
        total = np.zeros_like(projected)
        np.add.at(total, slots, delta)
        np.add(projected, total, out=projected, where=prediction.dynamic[..., None] & (total != 0))

    axes, spin, regular = _material_frame(projected[slots], bary)
    frame = np.zeros((*shape, 3, 3), dtype=dtype)
    frame[rows] = axes
    error = np.zeros_like(target_frame)
    error[rows] = np.where((mask & regular[:, None])[..., None], axes[:, :2] - target, 0)
    gradient = np.zeros((*target_frame.shape, width, 3), dtype=dtype)
    primary, secondary, normal = (axes[:, axis, :, None, None] for axis in range(3))
    roll, pitch, yaw = (spin[:, axis, None] for axis in range(3))
    derivative = np.stack((secondary * yaw - normal * pitch, normal * roll - primary * yaw), axis=1)
    gradient[rows] = np.where(mask[:, :, None, None, None], derivative, 0)
    velocity = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return FrameAlignment(prediction.predicted_position, projected, velocity, frame, error, gradient, correction)
