"""Quadratic affine transfer in prescribed moving Cartesian frames."""

from math import prod
from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held
from neuron_sim.mpm.domain.mpm_domain_transfer import reference as domain
from neuron_sim.primitives.vector_math.reference import quat_to_mat
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection
from neuron_sim.mpm.core.mpm_quadratic_transfer.reference import _OFFSETS, _stencil


class Frame(NamedTuple):
    """World origin, local-to-world unit wxyz, origin velocity and world angular velocity."""

    origin: np.ndarray
    quat: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray


class Transfer(NamedTuple):
    local_position: np.ndarray
    relative_velocity: np.ndarray
    relative_affine: np.ndarray
    node_index: np.ndarray
    neighbor_valid: np.ndarray
    weight_sum: np.ndarray
    weight: np.ndarray
    status: np.ndarray
    updated: np.ndarray
    grid_mass: np.ndarray
    grid_momentum: np.ndarray
    grid_velocity: np.ndarray
    relative_velocity_new: np.ndarray
    relative_affine_new: np.ndarray
    local_position_new: np.ndarray
    particle_position: np.ndarray
    particle_velocity_new: np.ndarray
    particle_affine_new: np.ndarray


def _frame(frame, nenv, dtype):
    fields = []
    for value, width in zip(frame, (3, 4, 3, 3), strict=True):
        field = np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, width))
        if not np.isfinite(field).all():
            raise ValueError('expected finite frame data')
        fields.append(field[:, None])
    origin, quat, velocity, omega = fields
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    if np.any(norm == 0) or not np.isfinite(norm).all():
        raise ValueError('expected a nonzero quaternion with finite norm')
    rotation = quat_to_mat(quat / norm)
    spin = np.cross(omega[..., None, :], np.eye(3, dtype=dtype)).swapaxes(-1, -2)
    return origin, rotation, velocity, spin


def _apply(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


def _fit(weight, samples, delta):
    """Rectangular clipping preserves product weights, hence diagonal covariance."""
    weights = weight[..., None]
    mean = (weights * samples).sum(axis=-2)
    center = (weights * delta).sum(axis=-2)
    centered = delta - center[..., None, :]
    weighted = weights * centered
    moment = (weighted * centered).sum(axis=-2)
    cross = (samples - mean[..., None, :]).swapaxes(-1, -2) @ weighted
    low = np.where(weights > 0, _OFFSETS, 3).min(axis=-2)
    high = np.where(weights > 0, _OFFSETS, -1).max(axis=-2)
    observed = (high > low) & (moment > 0)
    slope = np.divide(cross, moment[..., None, :], out=np.zeros_like(cross), where=observed[..., None, :])
    return mean - _apply(slope, center), slope


def run(position, mass, velocity, affine, valid, frame, frame_out, spacing, grid_shape, dt) -> Transfer:
    """Transfer (env, particle) world fields; affine[i,j] = d velocity_i / d x_j.

    Frame fields are shared or per environment. Grid vectors are relative,
    in input axes. Advance fitted local position by dt (scalar or per env),
    then transport with frame_out at that new lever arm. This prescribes
    coordinate transport, not inertial free flight or extra body forces.

    Domain-transfer status and normalized 27-slot weights apply. A clipped stencil
    preserves mass but its affine momentum can have a nonzero first moment.
    Unobserved local slope columns are zero. Without positive support keep
    all world fields unchanged, even when the frame moves. A node of mass at or
    below the smallest normal number of the dtype is empty
    (``mpm_grid_update.static.held``: its reciprocal is inf on the device):
    grid velocity 0.
    """
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in (mass, velocity, affine)):
        raise TypeError('particle fields must share float32 or float64 precision')
    if valid.ndim != 2 or valid.dtype != np.bool_ or mass.shape != valid.shape:
        raise ValueError('expected mass and boolean validity on (env, particle)')
    if position.shape != (*mass.shape, 3) or velocity.shape != position.shape or affine.shape != (*position.shape, 3):
        raise ValueError('inconsistent particle shapes')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 0):
        raise ValueError('expected three nonnegative node counts')
    count = prod(map(int, shape))
    if count > np.iinfo(np.int32).max:
        raise ValueError('node count exceeds int32 indexing')
    spacing = np.asarray(spacing, dtype=dtype)
    if spacing.shape not in ((), (3,)) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('expected positive finite scalar or xyz spacing')

    origin, rotation, speed, spin = _frame(frame, len(position), dtype)
    inverse = rotation.swapaxes(-1, -2)
    active = valid & (mass > 0)
    arm = np.where(active[..., None], position, origin) - origin
    local = _apply(inverse, arm)
    slip = np.where(active[..., None], velocity, speed) - speed - _apply(spin, arm)
    relative = _apply(inverse, slip)
    gradient = inverse @ (np.where(active[..., None, None], affine, spin) - spin) @ rotation

    index, inside, weight, _ = _stencil(local, active, np.zeros(3, dtype=dtype), spacing, shape.astype(np.intp))
    total = weight.sum(axis=-1)
    updated = total > 0
    np.divide(weight, total[..., None], out=weight, where=updated[..., None])
    status = np.select(
        [~active, ~inside.any(axis=-1), ~updated, inside.all(axis=-1)],
        [domain.INACTIVE, domain.OUTSIDE, domain.ZERO_WEIGHT, domain.INTERIOR], default=domain.TRUNCATED,
    ).astype(np.uint8)

    grid_mass = np.zeros((len(position), count), dtype=dtype)
    momentum = np.zeros((*grid_mass.shape, 3), dtype=dtype)
    slots = np.nonzero(weight > 0)
    env, particle, _ = slots
    target = env, index[slots]
    delta = np.zeros((*weight.shape, 3), dtype=dtype)
    nodes = np.stack(np.unravel_index(index[slots], shape), axis=-1).astype(dtype)
    delta[slots] = nodes * spacing - local[env, particle]
    nodal = relative[env, particle] + _apply(gradient[env, particle], delta[slots])
    amount = mass[env, particle] * weight[slots]
    np.add.at(grid_mass, target, amount)
    np.add.at(momentum, target, amount[:, None] * nodal)
    grid = np.divide(momentum, grid_mass[..., None], out=np.zeros_like(momentum), where=held(grid_mass)[..., None])
    samples = np.zeros_like(delta)
    samples[slots] = grid[target]
    fitted, slope = _fit(weight, samples, delta)
    advanced = mpm_particle_advection(local, fitted, dt, updated)

    origin, rotation, speed, spin = _frame(frame_out, len(position), dtype)
    arm = _apply(rotation, advanced)
    world_position = np.where(updated[..., None], origin + arm, position)
    world_velocity = np.where(updated[..., None], speed + _apply(spin, arm) + _apply(rotation, fitted), velocity)
    world_affine = np.where(updated[..., None, None], spin + rotation @ slope @ rotation.swapaxes(-1, -2), affine)
    return Transfer(local, relative, gradient, index, inside, total, weight, status, updated, grid_mass, momentum,
                    grid, fitted, slope, advanced, world_position, world_velocity, world_affine)
