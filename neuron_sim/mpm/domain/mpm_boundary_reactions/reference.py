"""External impulse accounting for MPM boundary projections."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held


class Reactions(NamedTuple):
    node_impulse: np.ndarray
    particle_impulse: np.ndarray
    material_impulse: np.ndarray
    unassigned_impulse: np.ndarray
    particle_power: np.ndarray
    material_power: np.ndarray
    unassigned_power: np.ndarray
    reaction_impulse: np.ndarray
    force: np.ndarray
    torque: np.ndarray
    power: np.ndarray


def mpm_boundary_reactions(
    position, grid_mass, before, after, wall_velocity, reference, dt,
    mass, material, node_index, weight, particle_valid, neighbor_valid, nmaterial,
):
    """Account for each boundary separately, not for internal phase exchange.

    Supply bulk velocities (env, boundary, node, xyz) immediately bracketing
    each projection. For overlapping walls use intermediate states or isolated
    increments; a combined jump cannot identify individual reactions. Grid
    mass is (env, node), position adds xyz. Wall velocity broadcasts to before
    (use a singleton node axis for translation), reference to (env, boundary, 3).
    All real arrays share precision; dt is a positive scalar.

    Particle mass, material and particle_valid are (env, particle); node_index,
    weight and neighbor_valid append slots. Missing mass stays unassigned at
    the node; excess contributions share in proportion to their sum. Empty
    nodes never respond. A node whose larger of grid mass and particle support
    is at or below the smallest normal number of the dtype shares by the raw
    contributions (divides by 1, as a node of neither; its reciprocal is inf
    on the device, ``mpm_grid_update.static.held``). Particle and material fields sum over nodes.

    All outputs start with (env, boundary). Node, particle, material and
    unassigned (node) fields are grid-side, using local wall velocity for
    work rate, not kinetic energy change. The last four fields are wall-side
    totals about reference. Vectors append xyz.
    """
    dt = np.asarray(dt, dtype=grid_mass.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('dt must be a positive finite scalar')
    nenv, nnode = grid_mass.shape
    if before.ndim != 4 or before.shape != after.shape or before.shape != (nenv, before.shape[1], nnode, 3):
        raise ValueError('expected per-boundary grid velocities')
    occupied = grid_mass[:, None, :, None] > 0
    impulse = np.zeros_like(before)
    np.subtract(after, before, out=impulse, where=occupied)
    np.multiply(impulse, grid_mass[:, None, :, None], out=impulse, where=occupied)
    loaded = np.any(impulse != 0, axis=-1, keepdims=True)
    reference = np.broadcast_to(reference, (*before.shape[:2], 3))
    arm = np.where(loaded, position[:, None] - reference[:, :, None], 0)
    node_force = impulse / dt
    node_power = np.sum(node_force * np.where(loaded, wall_velocity, 0), axis=-1)

    active = (particle_valid & (mass > 0))[..., None] & neighbor_valid & (weight > 0)
    env, particle, slot = np.nonzero(active)
    node = node_index[env, particle, slot]
    phase = material[env, particle]
    if np.any(node < 0) or np.any(node >= grid_mass.shape[1]):
        raise IndexError('active node outside grid')
    if np.any(phase < 0) or np.any(phase >= nmaterial):
        raise IndexError('active material outside grid')
    contribution = mass[env, particle] * weight[env, particle, slot]
    support = np.zeros_like(grid_mass)
    np.add.at(support, (env, node), contribution)
    denominator = np.maximum(grid_mass, support)
    denominator = np.where(held(denominator), denominator, 1)
    missing = np.maximum(grid_mass - support, 0) / denominator
    share = contribution[:, None] / denominator[env, node, None]
    allocated = impulse[env, :, node] * share[..., None]
    work_rate = node_power[env, :, node] * share

    def collect(group, count):
        total = np.zeros((*before.shape[:2], count, 3), dtype=grid_mass.dtype)
        power = np.zeros(total.shape[:-1], dtype=grid_mass.dtype)
        index = (env, slice(None), group)
        np.add.at(total, index, allocated)
        np.add.at(power, index, work_rate)
        return total, power

    particle_impulse, particle_power = collect(particle, mass.shape[1])
    material_impulse, material_power = collect(phase, nmaterial)
    reaction = -impulse.sum(axis=2)
    return Reactions(
        impulse, particle_impulse, material_impulse, impulse * missing[:, None, :, None],
        particle_power, material_power, node_power * missing[:, None], reaction, reaction / dt,
        -np.cross(arm, node_force).sum(axis=2), -node_power.sum(axis=2),
    )
