"""Velocity-level compliant coupling of an MPM grid and PBD material points."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held


class Exchange(NamedTuple):
    grid_momentum: np.ndarray
    grid_velocity: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    local_velocity: np.ndarray
    point_velocity: np.ndarray
    impulse: np.ndarray
    grid_impulse: np.ndarray
    particle_impulse: np.ndarray
    reaction: np.ndarray
    no_response: np.ndarray


def mpm_pbd_exchange(timestep, grid_mass, grid_momentum, grid_valid, position, velocity, inv_mass, valid,
                     node_index, weight, neighbor_valid, bindings, weights, compliance, point_valid) -> Exchange:
    """Sweep points in order, then drift dynamic particles once with final velocities.

    Grid and particle scalars are (E,G) and (E,P); vectors append xyz.
    Each (E,C) point has grid slots (E,C,S) and shared distinct particle
    indices (C,B) with barycentric weights (E,C,B). Merge repeated grid
    indices and normalize surviving positive-mass support once for both
    gather and scatter; a node of mass at or below the smallest normal number
    of the dtype is unoccupied (``mpm_grid_update.static.held``: its inverse
    mass overflows). Local and point velocities are pre-impulse samples.
    The point receives (local - point)/(effective inverse mass + compliance/dt²).
    Particle impulse excludes the share delivered to fixed supports (reaction).
    Unsupported points report no_response. Unoccupied nodes retain input
    momentum but have zero velocity and impulse. Padded particles are zero.
    """
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive scalar timestep')
    reals = (grid_mass, grid_momentum, velocity, inv_mass, weight, weights, compliance)
    if dtype not in (np.float32, np.float64) or any(array.dtype != dtype for array in reals):
        raise TypeError('expected matching float32 or float64 arrays')
    masks = (grid_valid, valid, neighbor_valid, point_valid)
    if any(mask.dtype != np.bool_ for mask in masks):
        raise TypeError('expected boolean masks')
    if bindings.ndim != 2 or bindings.dtype.kind not in 'iu' or node_index.dtype.kind not in 'iu':
        raise ValueError('expected integer (C,B) bindings and grid indices')
    shape = (len(position), len(bindings))
    if (grid_mass.ndim != 2 or len(grid_mass) != len(position) or grid_valid.shape != grid_mass.shape
            or grid_momentum.shape != (*grid_mass.shape, 3) or inv_mass.ndim != 2 or valid.shape != inv_mass.shape
            or position.shape != (*inv_mass.shape, 3) or velocity.shape != position.shape
            or node_index.ndim != 3 or node_index.shape[:2] != shape or weight.shape != node_index.shape
            or neighbor_valid.shape != weight.shape or weights.shape != (*shape, bindings.shape[1])
            or compliance.shape != shape or point_valid.shape != shape):
        raise ValueError('inconsistent grid, particle or point shapes')
    if np.any(bindings < 0) or np.any(bindings >= position.shape[1]):
        raise IndexError('particle outside binding range')
    active = point_valid & valid[:, bindings].all(axis=-1)
    if np.any(np.diff(np.sort(bindings[active.any(axis=0)]), axis=1) == 0):
        raise ValueError('expected distinct binding indices')
    for values in (grid_mass[grid_valid], inv_mass[valid], compliance[active], weights[active],
                   weight[neighbor_valid & active[..., None]]):
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError('expected finite nonnegative mass, mobility, compliance and weights')
    if np.any(np.abs(weights[active].sum(axis=1) - 1) > bindings.shape[1] * np.finfo(dtype).eps):
        raise ValueError('binding weights must sum to one')

    occupied = grid_valid & held(grid_mass)
    momentum = grid_momentum.copy()
    grid_delta = np.zeros_like(momentum)
    dynamic = valid & (inv_mass > 0)
    speed = np.where(dynamic[..., None], velocity, 0)
    particle_delta = np.zeros_like(speed)
    reaction = np.zeros_like(speed)
    local = np.zeros((*shape, 3), dtype=dtype)
    point = np.zeros_like(local)
    impulse = np.zeros_like(local)
    no_response = np.ones(shape, dtype=bool)
    for row, ends in enumerate(bindings):
        env, slot = np.nonzero(active[:, row, None] & neighbor_valid[:, row] & (weight[:, row] > 0))
        node = node_index[env, row, slot]
        if np.any(node < 0) or np.any(node >= grid_mass.shape[1]):
            raise IndexError('active node outside grid')
        keep = occupied[env, node]
        if not keep.any():
            continue
        keys, inverse = np.unique(env[keep] * grid_mass.shape[1] + node[keep].astype(np.intp), return_inverse=True)
        batch, nodes = np.divmod(keys, grid_mass.shape[1])
        coeff = np.zeros(len(keys), dtype=dtype)
        np.add.at(coeff, inverse, weight[env[keep], row, slot[keep]])
        total = np.zeros(len(position), dtype=dtype)
        np.add.at(total, batch, coeff)
        coeff /= total[batch]
        grid = batch, nodes
        np.add.at(local[:, row], batch, coeff[:, None] * (momentum[grid] / grid_mass[grid][:, None]))
        response = np.zeros_like(total)
        np.add.at(response, batch, coeff**2 / grid_mass[grid])
        rows = np.flatnonzero(total)
        particles = rows[:, None], ends
        bary = weights[rows, row]
        point[rows, row] = (bary[..., None] * speed[particles]).sum(axis=1)
        response[rows] += (bary**2 * inv_mass[particles]).sum(axis=1) + compliance[rows, row] / (dt * dt)
        impulse[rows, row] = (local[rows, row] - point[rows, row]) / response[rows, None]
        no_response[rows, row] = False
        kick = -coeff[:, None] * impulse[batch, row]
        grid_delta[grid] += kick
        momentum[grid] += kick
        share = bary[..., None] * impulse[rows, row, None]
        moving = dynamic[particles][..., None]
        particle_delta[particles] += np.where(moving, share, 0)
        reaction[particles] += np.where(moving, 0, share)
        speed[particles] += inv_mass[particles][..., None] * share

    updated = np.where(valid[..., None], position, 0)
    updated[dynamic] += dt * speed[dynamic]
    grid_speed = np.zeros_like(momentum)
    grid_speed[occupied] = momentum[occupied] / grid_mass[occupied, None]
    return Exchange(momentum, grid_speed, updated, speed, local, point, impulse, grid_delta,
                    particle_delta, reaction, no_response)
