"""Cable exchange on either supplied stencils or a particle-built MPM grid."""

from typing import NamedTuple

import numpy as np

from neuron_sim.coupling.deformable.mpm_cable_exchange.static import BINDING as BINDING
from neuron_sim.coupling.deformable.mpm_cable_exchange.static import TRANSFER_BINDING as TRANSFER_BINDING
from neuron_sim.mpm.core import mpm_particle_grid
from neuron_sim.mpm.core.mpm_affine_transfer.reference import _stencil
from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.static import held


class Exchange(NamedTuple):
    sample_position: np.ndarray
    sample_velocity: np.ndarray
    material_velocity: np.ndarray
    sample_impulse: np.ndarray
    grid_impulse: np.ndarray
    node_impulse: np.ndarray
    reaction: np.ndarray
    grid_velocity: np.ndarray
    velocity: np.ndarray


def exchange(position, velocity, inv_mass, edges, sample_edge, coordinate, grid_mass, grid_velocity,
             node_index, weight, neighbor_valid, axial_gain, transverse_gain, axial_limit, transverse_limit,
             fixed=False, sample_valid=True) -> Exchange:
    """Exchange once from incoming velocities, without advecting or rebuilding addresses.

    Cable vectors are (env, node, xyz), grid vectors (env, grid, xyz).
    Static edges (edge, 2) and sample_edge (sample,) select directed segments.
    Coordinate in [0, 1], validity, gains and limits broadcast to (env, sample).
    Stencil fields are (env, sample, slot); normalize positive valid weights
    over occupied nodes for both gather and scatter; a node of mass at or below
    the smallest normal number of the dtype is empty
    (``mpm_grid_update.static.held``: its reciprocal is inf on the device).
    No support, disabled samples and zero-length segments transfer nothing.

    Gains include the time step (impulse per unit speed). Independently cap
    the magnitudes of axial and transverse drag on the cable. Sample vectors
    describe the pre-update state; node_impulse excludes the opposing support
    reaction. Fixed and zero-inverse-mass nodes retain prescribed velocities.
    Feed both returned velocity arrays into the next exchange.
    """
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (velocity, grid_mass, grid_velocity, weight)
    ):
        raise TypeError('expected matching float32 or float64 states and weights')
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected cable vectors on (env, node, xyz)')
    if grid_mass.ndim != 2 or len(grid_mass) != len(position) or grid_velocity.shape != (*grid_mass.shape, 3):
        raise ValueError('expected grid mass and velocity on matching grids')
    if edges.ndim != 2 or edges.shape[1] != 2 or sample_edge.ndim != 1:
        raise ValueError('expected edges and one edge index per sample')
    if any(index.dtype.kind not in 'iu' for index in (edges, sample_edge, node_index)):
        raise TypeError('expected integer indices')
    if np.any(edges < 0) or np.any(edges >= position.shape[1]) or np.any(sample_edge < 0) or np.any(
        sample_edge >= len(edges)
    ):
        raise IndexError('invalid cable topology')
    shape = (len(position), len(sample_edge))
    if weight.ndim != 3 or weight.shape[:2] != shape or not weight.shape == node_index.shape == neighbor_valid.shape:
        raise ValueError('expected matching (env, sample, slot) stencil fields')
    fixed = np.broadcast_to(fixed, position.shape[:2])
    valid = np.broadcast_to(sample_valid, shape)
    if any(mask.dtype != np.bool_ for mask in (fixed, valid, neighbor_valid)):
        raise TypeError('expected boolean masks')
    inv_mass = np.broadcast_to(np.asarray(inv_mass, dtype=dtype), fixed.shape)
    fraction = np.broadcast_to(np.asarray(coordinate, dtype=dtype), shape)[..., None]
    if np.any(inv_mass < 0) or not np.all((fraction >= 0) & (fraction <= 1)):
        raise ValueError('expected nonnegative inverse mass and coordinates in [0, 1]')

    start, end = edges[sample_edge].T
    segment = position[:, end] - position[:, start]
    length = np.linalg.norm(segment, axis=-1)
    axis = segment / np.where(length > 0, length, 1)[..., None]
    sample_position = position[:, start] + fraction * segment
    sample_velocity = velocity[:, start] + fraction * (velocity[:, end] - velocity[:, start])

    active = valid & (length > 0)
    env, sample, slot = np.nonzero(active[..., None] & neighbor_valid & (weight > 0))
    node = node_index[env, sample, slot]
    if np.any(node < 0) or np.any(node >= grid_mass.shape[1]):
        raise IndexError('active node outside grid')
    occupied = held(grid_mass[env, node])
    weights = weight[env, sample, slot][occupied]
    env, sample, node = env[occupied], sample[occupied], node[occupied]
    total = np.zeros(shape, dtype=dtype)
    np.add.at(total, (env, sample), weights)
    share = (weights / total[env, sample])[:, None]
    relative = np.zeros_like(sample_velocity)
    slip = grid_velocity[env, node] - sample_velocity[env, sample]
    np.add.at(relative, (env, sample), share * slip)
    material = np.where((total > 0)[..., None], sample_velocity + relative, 0)

    def drag(component, gain, limit):
        gain = np.broadcast_to(np.asarray(gain, dtype=dtype), shape)
        limit = np.broadcast_to(np.asarray(limit, dtype=dtype), shape)
        if np.any(gain < 0) or np.any(limit < 0):
            raise ValueError('expected nonnegative gains and impulse limits')
        speed = np.linalg.norm(component, axis=-1)
        scale = np.divide(limit, speed, out=gain.copy(), where=speed > 0)
        return component * np.minimum(gain, scale)[..., None]

    axial = np.sum(relative * axis, axis=-1, keepdims=True) * axis
    impulse = drag(axial, axial_gain, axial_limit) + drag(relative - axial, transverse_gain, transverse_limit)
    grid_impulse = np.zeros_like(grid_velocity)
    np.add.at(grid_impulse, (env, node), -share * impulse[env, sample])
    node_impulse = np.zeros_like(velocity)
    np.add.at(node_impulse, (slice(None), start), (1 - fraction) * impulse)
    np.add.at(node_impulse, (slice(None), end), fraction * impulse)

    constrained = fixed | (inv_mass == 0)
    reaction = np.where(constrained[..., None], -node_impulse, 0)
    updated = velocity.copy()
    updated[~constrained] += node_impulse[~constrained] * inv_mass[~constrained, None]
    grid_updated = grid_velocity.copy()
    live = held(grid_mass)
    grid_updated[live] += grid_impulse[live] / grid_mass[live, None]
    return Exchange(sample_position, sample_velocity, material, impulse, grid_impulse, node_impulse,
                    reaction, grid_updated, updated)


class Transfer(NamedTuple):
    sample_position: np.ndarray
    sample_velocity: np.ndarray
    material_velocity: np.ndarray
    sample_impulse: np.ndarray
    grid_mass: np.ndarray
    grid_momentum: np.ndarray
    grid_impulse: np.ndarray
    grid_velocity: np.ndarray
    node_impulse: np.ndarray
    reaction: np.ndarray
    cable_velocity: np.ndarray
    particle_velocity: np.ndarray


def run(position, mass, velocity, valid, cable_position, cable_velocity, inv_mass, coordinate,
        coefficient, fixed=False, sample_valid=True, *, origin, spacing, grid_shape, edges, sample_edge) -> Transfer:
    """Force-free trilinear P2G, ordered cable impulses, then one PIC gather.

    Particle inputs follow mpm_particle_grid.run. Cable vectors (env,node,3)
    use inverse masses and fixed masks broadcast to (env,node). Shared edges
    (edge,2) are selected by sample_edge (sample,). Local material coordinate,
    coefficient (fraction of slip removed, both in [0,1]) and sample_valid
    broadcast to (env,sample). Collapsed or unsupported samples do not couple.
    A node of mass at or below the smallest normal number of the dtype is
    empty (``mpm_grid_update.static.held``): velocity 0, no sample uses it.

    Each sample sees prior updates. Its inverse effective mass is the sum of
    squared interpolation weights times inverse masses on both sides. Fixed
    ends contribute prescribed speed but zero mobility. Reaction cancels their
    share of node_impulse. Grid momentum is pre-exchange, velocities are final;
    particle velocity represents the grid after transfer, not additional mass.
    """
    dtype = position.dtype
    if cable_position.dtype != dtype or cable_velocity.dtype != dtype:
        raise TypeError('cable and particle vectors must share precision')
    if (cable_position.ndim != 3 or cable_position.shape[0] != len(position) or cable_position.shape[-1] != 3
            or cable_velocity.shape != cable_position.shape):
        raise ValueError('expected matching (env, node, 3) cable vectors')
    if edges.ndim != 2 or edges.shape[1] != 2 or sample_edge.ndim != 1:
        raise ValueError('expected edges and one edge index per sample')
    if edges.dtype.kind not in 'iu' or sample_edge.dtype.kind not in 'iu':
        raise TypeError('expected integer cable indices')
    if (np.any(edges < 0) or np.any(edges >= cable_position.shape[1])
            or np.any(sample_edge < 0) or np.any(sample_edge >= len(edges))):
        raise IndexError('invalid cable topology')
    shape = (len(position), len(sample_edge))
    fixed = np.broadcast_to(fixed, cable_position.shape[:2])
    enabled = np.broadcast_to(sample_valid, shape)
    if fixed.dtype != np.bool_ or enabled.dtype != np.bool_:
        raise TypeError('expected boolean cable masks')
    inverse = np.broadcast_to(np.asarray(inv_mass, dtype=dtype), fixed.shape)
    fraction = np.broadcast_to(np.asarray(coordinate, dtype=dtype), shape)
    gain = np.broadcast_to(np.asarray(coefficient, dtype=dtype), shape)
    if not np.all(np.isfinite(inverse) & (inverse >= 0)):
        raise ValueError('expected finite nonnegative inverse masses')
    if not np.all((fraction >= 0) & (fraction <= 1) & (gain >= 0) & (gain <= 1)):
        raise ValueError('expected coordinates and coefficients in [0, 1]')
    inverse = np.where(fixed, 0, inverse)
    grid_mass, momentum = mpm_particle_grid.run(position, mass, velocity, valid, origin, spacing, grid_shape)
    grid_mass = grid_mass.reshape(len(position), np.prod(grid_shape))
    momentum = momentum.reshape(*grid_mass.shape, 3)
    grid = np.divide(momentum, grid_mass[..., None], out=np.zeros_like(momentum), where=held(grid_mass)[..., None])
    start, end = edges[sample_edge].T
    segment = cable_position[:, end] - cable_position[:, start]
    points = cable_position[:, start] + fraction[..., None] * segment
    active = enabled & np.any(segment != 0, axis=-1)
    index, weight, _, _ = _stencil(points, active, origin, spacing, grid_shape)
    updated = cable_velocity.copy()
    speeds = np.zeros_like(points)
    material = np.zeros_like(points)
    impulses = np.zeros_like(points)
    grid_impulse = np.zeros_like(grid)
    node_impulse = np.zeros_like(updated)
    env = np.arange(len(position))[:, None]
    for sample, (left, right) in enumerate(edges[sample_edge]):
        alpha = fraction[:, sample, None]
        speed = updated[:, left] + alpha * (updated[:, right] - updated[:, left])
        speeds[:, sample] = speed
        target = env, index[:, sample]
        masses = grid_mass[target]
        occupied = held(masses)
        share = np.where(occupied, weight[:, sample], 0)
        total = share.sum(axis=1, keepdims=True)
        share /= np.where(total > 0, total, 1)
        slip = np.sum(share[..., None] * (grid[target] - speed[:, None]), axis=1)
        material[:, sample] = np.where(total > 0, speed + slip, 0)
        grid_scale = share / np.where(occupied, masses, 1)
        mobility = np.sum(share * grid_scale, axis=1, keepdims=True)
        mobility += (1 - alpha)**2 * inverse[:, left, None] + alpha**2 * inverse[:, right, None]
        impulse = gain[:, sample, None] * slip / np.where(total > 0, mobility, 1)
        impulses[:, sample] = impulse
        grid_impulse[target] -= share[..., None] * impulse[:, None]
        grid[target] -= grid_scale[..., None] * impulse[:, None]
        for node, portion in ((left, 1 - alpha), (right, alpha)):
            delta = portion * impulse
            node_impulse[:, node] += delta
            updated[:, node] += inverse[:, node, None] * delta

    reaction = np.where(inverse[..., None] == 0, -node_impulse, 0)
    nodes, weights, _, _ = _stencil(position, valid, origin, spacing, grid_shape)
    particle = mpm_grid_to_particle(grid, nodes, weights, valid, weights > 0)
    return Transfer(points, speeds, material, impulses, grid_mass, momentum, grid_impulse, grid,
                    node_impulse, reaction, updated, particle)
