"""Simultaneous directional velocity constraints on occupied MPM nodes."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.static import held


class Projection(NamedTuple):
    momentum: np.ndarray
    velocity: np.ndarray
    impulse: np.ndarray
    reaction: np.ndarray
    rank: np.ndarray
    redundant: np.ndarray
    conflict: np.ndarray
    particle_velocity: np.ndarray


def mpm_velocity_constraints(
    mass, momentum, direction, wall_velocity, enabled, node_index, weight, particle_valid, neighbor_valid
) -> Projection:
    """Minimize mass * |v - v_free|² / 2 subject to n·(v - v_wall) = 0.

    Mass is (env, node), momentum adds xyz. Boolean enabled (env, node,
    boundary) selects equations explicitly. Direction and wall_velocity
    have those axes plus xyz, or are shared as (env, boundary, 3) or
    (boundary, 3). All real inputs share float32 or float64 precision.

    Rank and flags are per node. Redundant means dependent but consistent;
    conflicting nodes reject the whole update. Empty nodes ignore constraints,
    retain momentum and have zero velocity; a node of mass at or below the
    smallest normal number of the dtype is empty (``mpm_grid_update.static.held``). Reaction (env, boundary, 3) sums
    opposite impulses using minimum-norm multipliers for unit directions.
    Particle inputs follow mpm_grid_to_particle (PIC, no renormalization).
    """
    dtype = mass.dtype
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (momentum, direction, wall_velocity, weight)
    ):
        raise TypeError('expected a common float32 or float64 precision')
    if mass.ndim != 2 or momentum.shape != (*mass.shape, 3) or np.any(mass < 0):
        raise ValueError('expected nonnegative node mass and xyz momentum')
    if enabled.ndim != 3 or enabled.shape[:2] != mass.shape or enabled.dtype != np.bool_:
        raise ValueError('expected boolean enabled on (env, node, boundary)')

    occupied = held(mass)
    velocity = np.zeros_like(momentum)
    velocity[occupied] = momentum[occupied] / mass[occupied, None]
    impulse = np.zeros_like(momentum)
    reaction = np.zeros((len(mass), enabled.shape[-1], 3), dtype=dtype)
    rank = np.zeros(mass.shape, dtype=np.int32)
    conflict = np.zeros_like(occupied)
    redundant = np.zeros_like(occupied)
    env, node = np.nonzero(occupied & enabled.any(axis=-1))

    def selected(field):
        if field.ndim == 3:
            field = field[:, None]
        return np.broadcast_to(field, (*enabled.shape, 3))[env, node]

    if env.size:
        active = enabled[env, node]
        axes = np.where(active[..., None], selected(direction), 0)
        wall = np.where(active[..., None], selected(wall_velocity), 0)
        length = np.linalg.norm(axes, axis=-1)
        if np.any(active & (length == 0)):
            raise ValueError('active constraints require nonzero directions')
        axes /= np.where(active, length, 1)[..., None]
        target = np.sum(axes * wall, axis=-1)
        left, singular, right = np.linalg.svd(axes, full_matrices=False)
        count = active.sum(axis=-1)
        eps = np.finfo(dtype).eps
        cutoff = eps * np.maximum(count, 3).astype(dtype) * singular[:, 0]
        keep = singular > cutoff[:, None]
        rank[env, node] = keep.sum(axis=-1)
        dependent = rank[env, node] < count
        left *= keep[:, None, :]
        components = left.swapaxes(1, 2) @ target[..., None]
        residual = np.abs((left @ components)[..., 0] - target)
        scale = 1 + np.abs(target) + (np.abs(left) @ np.abs(components))[..., 0]
        bad = dependent & (residual > 16 * eps * scale).any(axis=-1)
        conflict[env, node] = bad
        redundant[env, node] = dependent & ~bad

        rhs = target - np.sum(axes * velocity[env, node, None], axis=-1)
        rhs[bad] = 0
        divisor = np.where(keep, singular, 1)
        modes = np.sum(left * rhs[..., None], axis=1) / divisor
        delta = np.sum(right * modes[..., None], axis=1)
        velocity[env, node] += delta
        impulse[env, node] = mass[env, node, None] * delta
        multipliers = (left @ (modes / divisor)[..., None])[..., 0]
        np.add.at(reaction, env, -mass[env, node, None, None] * multipliers[..., None] * axes)

    particle = mpm_grid_to_particle(velocity, node_index, weight, particle_valid, neighbor_valid)
    return Projection(momentum + impulse, velocity, impulse, reaction, rank, redundant, conflict, particle)
