"""Two-sided impulse exchange between a quadratic MPM grid and cloth."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held
from neuron_sim.mpm.core.mpm_quadratic_transfer import reference as mpm_quadratic_transfer
from neuron_sim.primitives.vector_math.reference import norm
from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle


class Exchange(NamedTuple):
    sample_position: np.ndarray
    sample_velocity: np.ndarray
    sample_normal: np.ndarray
    sample_impulse: np.ndarray
    grid_mass: np.ndarray
    grid_momentum: np.ndarray
    grid_impulse: np.ndarray
    grid_velocity: np.ndarray
    node_impulse: np.ndarray
    reaction: np.ndarray
    cloth_velocity: np.ndarray
    particle_velocity: np.ndarray


def mpm_cloth_exchange(
    position, mass, velocity, valid, origin, spacing, grid_shape,
    cloth_position, cloth_velocity, cloth_mass, fixed, face, sample_face, barycentric,
    friction, normal_limit=np.inf,
):
    """Scatter particles, process samples in order, then gather PIC velocities.

    Particle inputs follow mpm_quadratic_transfer.run. Cloth mass and fixed
    mask are (env, vertex), positions and velocities append xyz. Free nodes
    require positive mass. Shared face (triangle, 3), sample_face (sample,)
    and barycentric (sample, 3) specify
    triangle indices and nonnegative unit-sum coordinates. Nonnegative friction
    and normal impulse limit broadcast to (env, sample). Reals share precision.

    Sample velocity is read just before each exchange. Normalize sample weights
    over occupied nodes only; a node of mass at or below the smallest normal
    number of the dtype is empty (``mpm_grid_update.static.held``: the inverse
    mass a sample spreads to it overflows). Cancel either sign of normal slip up to the limit,
    then oppose tangential slip within the Coulomb cone. Sample impulse acts on
    cloth, including fixed nodes; reaction is the support impulse on cloth.
    Grid momentum is pre-exchange, grid and cloth velocities are post-exchange.
    """
    dtype = position.dtype
    if np.any(~fixed & (cloth_mass <= 0)):
        raise ValueError('free cloth vertices require positive mass')
    transfer = mpm_quadratic_transfer.run(position, mass, velocity, valid, origin, spacing, grid_shape, 0)
    grid_mass = transfer.grid_mass
    grid_velocity = transfer.grid_velocity
    grid_impulse = np.zeros_like(grid_velocity)
    node_impulse = np.zeros_like(cloth_velocity)
    updated = cloth_velocity.copy()
    inverse = np.divide(1, cloth_mass, out=np.zeros_like(cloth_mass), where=~fixed & (cloth_mass > 0))
    corners = face[sample_face]
    bary = np.asarray(barycentric, dtype=dtype)
    vertices = cloth_position[:, corners]
    points = np.sum(vertices * bary[..., None], axis=2)
    first, second, third = np.moveaxis(vertices, 2, 0)
    area = np.cross(second - first, third - first)
    length = norm(area)
    normal = area / np.where(length > 0, length, 1)[..., None]
    speeds = np.zeros_like(points)
    impulses = np.zeros_like(points)
    limit = np.broadcast_to(np.asarray(normal_limit, dtype=dtype), length.shape)
    mu = np.broadcast_to(np.asarray(friction, dtype=dtype), length.shape)
    index, inside, weight, _ = mpm_quadratic_transfer._stencil(
        points, length > 0, np.asarray(origin, dtype=dtype), np.asarray(spacing, dtype=dtype),
        np.asarray(grid_shape, dtype=np.intp),
    )
    env = np.arange(len(position))[:, None]
    for sample, nodes in enumerate(corners):
        shape = bary[sample]
        speeds[:, sample] = np.sum(updated[:, nodes] * shape[:, None], axis=1)
        if not grid_mass.shape[1]:
            continue
        target = env, np.maximum(index[:, sample], 0)
        masses = grid_mass[target]
        occupied = inside[:, sample] & held(masses)
        weights = np.where(occupied, weight[:, sample], 0)
        total = weights.sum(axis=1, keepdims=True)
        weights /= np.where(total > 0, total, 1)
        grid_inverse = weights / np.where(occupied, masses, 1)
        mobility = np.sum(weights * grid_inverse, axis=1) + np.sum(shape**2 * inverse[:, nodes], axis=1)
        effective = np.divide(1, mobility, out=np.zeros_like(mobility), where=total[:, 0] > 0)
        relative = np.sum(weights[..., None] * grid_velocity[target], axis=1) - speeds[:, sample]
        axis = normal[:, sample]
        slip = np.sum(relative * axis, axis=1)
        tangent = relative - slip[:, None] * axis
        speed = norm(tangent)
        bound = limit[:, sample]
        normal_impulse = np.clip(effective * slip, -bound, bound)
        friction_limit = mu[:, sample] * np.abs(normal_impulse)
        scale = np.minimum(effective, friction_limit / np.where(speed > 0, speed, 1))
        impulse = normal_impulse[:, None] * axis + scale[:, None] * tangent
        impulses[:, sample] = impulse
        delta = -weights[..., None] * impulse[:, None]
        np.add.at(grid_impulse, target, delta)
        np.add.at(grid_velocity, target, -grid_inverse[..., None] * impulse[:, None])
        share = shape[:, None] * impulse[:, None]
        node_impulse[:, nodes] += share
        change = inverse[:, nodes, None] * share
        updated[:, nodes] = np.where(change != 0, updated[:, nodes] + change, updated[:, nodes])

    reaction = np.where(fixed[..., None], -node_impulse, 0)
    recovered = mpm_grid_to_particle(
        grid_velocity, transfer.node_index, transfer.weight, valid & (mass > 0), transfer.neighbor_valid,
    )
    return Exchange(points, speeds, normal, impulses, grid_mass, transfer.grid_momentum, grid_impulse,
                    grid_velocity, node_impulse, reaction, updated, recovered)
