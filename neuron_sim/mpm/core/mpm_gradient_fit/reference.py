"""Local affine velocity reconstruction on incomplete MPM stencils."""

from typing import NamedTuple

import numpy as np


class Fit(NamedTuple):
    neighbor_valid: np.ndarray
    valid: np.ndarray
    rank: np.ndarray
    projector: np.ndarray
    velocity_gradient: np.ndarray
    velocity: np.ndarray
    deformation_gradient: np.ndarray
    residual: np.ndarray


def mpm_gradient_fit(position, grid_position, grid_velocity, node_index, weight, deformation_gradient,
                     dt, particle_valid, neighbor_valid):
    """Fit v_node = velocity + L @ (x_node - position) in physical coordinates.

    Particle and grid vectors have shapes (env, particle, 3) and (env, node, 3).
    Local indices, weights and neighbor masks append a slot axis to particle_valid.
    Supply grid activity in neighbor_valid. Only enabled slots of weight above
    the smallest normal number of the dtype participate; valid means
    translation support, not necessarily full rank.

    The fit is made in units of the stencil's reach (the largest centered
    node distance, about the cell): the design is divided by it, so the
    decisions below do not depend on the length unit. projector selects the
    observable spatial subspace of that centered weighted design: singular
    values above max(3, count) * eps * largest, provided the square of that
    cutoff is above the smallest normal number of the dtype. Below it the
    weight of the stencil relative to the cell is too small for the rank
    decision to be made in normal numbers (gradual underflow decides it, and
    the devices disagree), and the fit has no gradient support: rank 0, L 0.
    L vanishes on the complement. The weight floor and that one keep the
    device's reciprocals of the largest weight and of the squared singular
    values finite (a subnormal one's reciprocal is inf). Residual is the
    weighted RMS Euclidean velocity error.
    Empty support gives zero fit and unchanged F. Scalar or per-environment dt
    advances F by left multiplication with I + dt L, including partial fits.
    """
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (grid_position, grid_velocity, weight, deformation_gradient)
    ):
        raise TypeError('real fields must share float32 or float64 precision')
    if particle_valid.dtype != np.bool_ or neighbor_valid.dtype != np.bool_ or node_index.dtype.kind not in 'iu':
        raise TypeError('expected boolean masks and integer node indices')
    if particle_valid.ndim != 2 or position.shape != (*particle_valid.shape, 3) or (
        deformation_gradient.shape != (*position.shape, 3)
    ):
        raise ValueError('inconsistent particle fields')
    if grid_position.ndim != 3 or grid_position.shape != (len(position), grid_position.shape[1], 3) or (
        grid_velocity.shape != grid_position.shape
    ):
        raise ValueError('inconsistent grid fields')
    if weight.ndim != 3 or weight.shape[:2] != particle_valid.shape or not (
        weight.shape == node_index.shape == neighbor_valid.shape
    ):
        raise ValueError('inconsistent neighbor fields')

    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(position),))
    tiny = np.finfo(dtype).tiny
    active = particle_valid[..., None] & neighbor_valid & (weight > tiny)
    valid = active.any(axis=-1)
    result = Fit(active, valid, np.zeros(valid.shape, np.int32), np.zeros_like(deformation_gradient),
                 np.zeros_like(deformation_gradient), np.zeros_like(position), deformation_gradient.copy(),
                 np.zeros(valid.shape, dtype))
    if not valid.any():
        return result

    env, particle = np.nonzero(valid)
    mask = active[valid]
    index = node_index[valid]
    if np.any(mask & ((index < 0) | (index >= grid_position.shape[1]))):
        raise IndexError('active node index outside grid')
    anchor = np.take_along_axis(index, mask.argmax(axis=1)[:, None], axis=1)
    nodes = np.where(mask, index, anchor)
    weights = np.where(mask, weight[valid], 0)
    weights /= weights.max(axis=1, keepdims=True)
    weights /= weights.sum(axis=1, keepdims=True)

    def center(field):
        base = field[env[:, None], anchor]
        delta = field[env[:, None], nodes] - base
        mean = weights[:, None, :] @ delta
        return base, mean, delta - mean

    origin, offset, distance = center(grid_position)
    reference, drift, change = center(grid_velocity)
    scale = np.sqrt(weights[..., None])
    reach = np.abs(distance).max(axis=(1, 2))[:, None, None]
    unit = np.divide(1, reach, out=np.zeros_like(reach), where=reach > tiny)
    left, singular, axes = np.linalg.svd(scale * (distance * unit), full_matrices=False)
    size = np.maximum(3, mask.sum(axis=1, keepdims=True)).astype(dtype)
    cutoff = size * np.finfo(dtype).eps * singular[:, :1]
    keep = (singular > cutoff) & (cutoff**2 > tiny)
    inverse = np.divide(unit[:, :, 0], singular, out=np.zeros_like(singular), where=keep)
    slope = ((scale * change).swapaxes(1, 2) @ left * inverse[:, None, :]) @ axes
    result.rank[valid] = keep.sum(axis=1)
    result.projector[valid] = axes.swapaxes(1, 2) @ (keep[..., None] * axes)
    result.velocity_gradient[valid] = slope
    relative = position[valid, None, :] - origin - offset
    result.velocity[valid] = (reference + drift + relative @ slope.swapaxes(1, 2))[:, 0]
    error = change - distance @ slope.swapaxes(1, 2)
    result.residual[valid] = np.linalg.norm(scale * error, axis=(1, 2))

    advance = (step[env] != 0) & keep.any(axis=1)
    rows = env[advance], particle[advance]
    increment = np.eye(3, dtype=dtype) + step[rows[0], None, None] * slope[advance]
    result.deformation_gradient[rows] = increment @ deformation_gradient[rows]
    return result
