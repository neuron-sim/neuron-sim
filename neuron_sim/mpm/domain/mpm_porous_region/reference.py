"""Directional MPM drag in translating porous boxes."""

import numpy as np

from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.static import held


def mpm_porous_region(
    position, mass, momentum, center, half_extent, rotation, region_velocity, drag, enabled,
    time, dt, node_index, weight, particle_valid, neighbor_valid,
):
    """Return momentum, grid velocity, net grid impulse, reaction, dissipation and PIC velocity.

    Mass is (env, node), enabled and dissipation are (env, region). Vectors
    append xyz; rotation appends (3, 3), with material axes as world columns.
    Reals share float32 or float64 precision. Stencils follow mpm_grid_to_particle.

    Sample closed boxes at center + time * region_velocity, in supplied order.
    Each relative principal speed is divided by 1 + dt * drag (rates in 1/s).
    Each region receives the opposite momentum change and records the kinetic
    energy lost in its own frame. Disabled regions are ignored. Empty nodes
    keep their momentum but have zero velocity; a node of mass at or below the
    smallest normal number of the dtype is empty (``mpm_grid_update.static.held``).
    Zero rates or dt do no work.
    """
    dtype = mass.dtype
    if dtype not in (np.float32, np.float64) or mass.ndim != 2 or enabled.ndim != 2 or len(enabled) != len(mass):
        raise ValueError('expected floating grid mass and matching environment axes')
    if enabled.dtype != bool or particle_valid.dtype != bool or neighbor_valid.dtype != bool:
        raise ValueError('validity masks must be boolean')
    if (particle_valid.ndim != 2 or len(particle_valid) != len(mass) or node_index.ndim != 3
            or node_index.shape[:2] != particle_valid.shape or neighbor_valid.shape != node_index.shape
            or node_index.dtype.kind not in 'iu'):
        raise ValueError('invalid particle stencil')
    occupied = mass > 0
    if not np.all(np.isfinite(mass)) or np.any(mass < 0):
        raise ValueError('mass must be finite and nonnegative')
    for field, mask, tail in (
        (position, occupied, (3,)), (momentum, occupied, (3,)), (center, enabled, (3,)),
        (half_extent, enabled, (3,)), (rotation, enabled, (3, 3)), (region_velocity, enabled, (3,)),
        (drag, enabled, (3,)), (weight, particle_valid[..., None] & neighbor_valid, ()),
    ):
        if field.dtype != dtype or field.shape != mask.shape + tail or not np.all(np.isfinite(field[mask])):
            raise ValueError('inconsistent field shape, precision or nonfinite active value')
    if np.any(half_extent[enabled] < 0) or np.any(drag[enabled] < 0):
        raise ValueError('half extents and drag must be nonnegative')
    axes = rotation[enabled]
    tolerance = 16 * np.finfo(dtype).eps
    if np.any(np.abs(axes.swapaxes(-1, -2) @ axes - np.eye(3, dtype=dtype)) > tolerance) or np.any(
        np.linalg.det(axes) <= 0
    ):
        raise ValueError('rotation must be right-handed and orthonormal')
    if np.ndim(time) or np.ndim(dt):
        raise ValueError('time and dt must be scalars')
    time, dt = dtype.type(time), dtype.type(dt)
    if not np.isfinite(time) or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite time and finite nonnegative dt')

    occupied = held(mass)
    updated = momentum.copy()
    velocity = np.zeros_like(momentum)
    velocity[occupied] = momentum[occupied] / mass[occupied, None]
    reaction = np.zeros_like(center)
    dissipation = np.zeros(enabled.shape, dtype=dtype)
    for region in range(enabled.shape[1]):
        rows = enabled[:, region] & (dt > 0) & np.any(drag[:, region] > 0, axis=-1)
        env, node = np.nonzero(occupied & rows[:, None])
        frame = rotation[env, region]
        medium = region_velocity[env, region]
        offset = position[env, node] - (center[env, region] + time * medium)
        local = np.einsum('bij,bi->bj', frame, offset)
        inside = np.all(np.abs(local) <= half_extent[env, region], axis=-1)
        env, node = env[inside], node[inside]
        frame = frame[inside]
        relative = velocity[env, node] - medium[inside]
        before = np.einsum('bij,bi->bj', frame, relative)
        with np.errstate(over='ignore'):
            strength = dt * drag[env, region]
        fraction = np.divide(strength, 1 + strength, out=np.ones_like(strength), where=np.isfinite(strength))
        lost = before * fraction
        change = np.einsum('bij,bj->bi', frame, lost)
        new_velocity = velocity[env, node] - change
        new_momentum = np.where(change != 0, mass[env, node, None] * new_velocity, updated[env, node])
        np.add.at(reaction[:, region], env, updated[env, node] - new_momentum)
        energy = .5 * mass[env, node] * np.sum(lost * (2 * before - lost), axis=-1)
        np.add.at(dissipation[:, region], env, energy)
        updated[env, node] = new_momentum
        velocity[env, node] = new_velocity

    impulse = np.zeros_like(momentum)
    impulse[occupied] = updated[occupied] - momentum[occupied]
    particle = mpm_grid_to_particle(velocity, node_index, weight, particle_valid, neighbor_valid)
    return updated, velocity, impulse, reaction, dissipation, particle
