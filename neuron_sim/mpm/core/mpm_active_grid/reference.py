"""Frame-local sparse MPM node addresses and force-free PIC transfer."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.static import held


class ActiveGrid(NamedTuple):
    node_key: np.ndarray
    node_index: np.ndarray
    count: np.ndarray
    revoked: np.ndarray
    grid_mass: np.ndarray
    grid_momentum: np.ndarray
    grid_velocity: np.ndarray
    particle_velocity_new: np.ndarray


def run(mass, velocity, material, node_coord, weight, particle_valid, neighbor_valid, capacity, previous=None):
    """Compact (material, x, y, z) in first particle/slot order per environment.

    Mass, material and particle_valid have shape (env, particle); weight and
    neighbor_valid append a slot axis. Velocity and integer node_coord append
    xyz to mass and weight respectively. Only enabled, positive mass/weight
    entries participate. Weights are not renormalized. A node of mass at or
    below the smallest normal number of the dtype is empty
    (``mpm_grid_update.static.held``: its reciprocal is inf on the device):
    velocity 0.

    node_key has shape (env, capacity, 4); only the first count rows are live.
    node_index maps slots to local rows (-1 if inactive). revoked is a mask
    on the previous ActiveGrid's rows, true for keys absent now, independent
    of changes in row number or capacity. No previous frame means zero old
    rows. Insufficient capacity rejects the batch without modifying previous.
    """
    dtype = mass.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype or weight.dtype != dtype:
        raise TypeError('mass, velocity and weight must share float32 or float64 precision')
    if mass.ndim != 2 or velocity.shape != (*mass.shape, 3) or material.shape != mass.shape:
        raise ValueError('expected particle fields on (env, particle) with xyz velocity')
    if weight.ndim != 3 or weight.shape[:2] != mass.shape or node_coord.shape != (*weight.shape, 3):
        raise ValueError('expected weights on (env, particle, slot) with xyz coordinates')
    if particle_valid.shape != mass.shape or neighbor_valid.shape != weight.shape:
        raise ValueError('validity shapes must match mass and weight')
    if particle_valid.dtype != np.bool_ or neighbor_valid.dtype != np.bool_:
        raise TypeError('expected boolean validity masks')
    if any(field.dtype.kind not in 'iu' or not np.can_cast(field.dtype, np.int64) for field in (material, node_coord)):
        raise TypeError('material and coordinates must be integers representable as int64')
    if not isinstance(capacity, (int, np.integer)) or isinstance(capacity, bool) or capacity < 0:
        raise ValueError('expected nonnegative integer capacity')

    nenv = len(mass)
    active = (particle_valid & (mass > 0))[..., None] & neighbor_valid & (weight > 0)
    env, particle, slot = np.nonzero(active)
    keys = np.column_stack((env, material[env, particle], node_coord[env, particle, slot]))
    revoked = np.zeros((nenv, 0), dtype=bool)
    if previous is not None:
        if len(previous.count) != nenv:
            raise ValueError('previous frame has different environment count')
        revoked = np.zeros(previous.node_key.shape[:2], dtype=bool)
        old = np.nonzero(np.arange(revoked.shape[1]) < previous.count[:, None])
        keys = np.vstack((keys, np.column_stack((old[0], previous.node_key[old]))))

    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    if previous is not None:
        revoked[old] = first[inverse[len(env):]] >= len(env)
    live = np.flatnonzero(first < len(env))
    order = live[np.argsort(first[live])]
    rows = first[order]
    owners = env[rows]
    count = np.bincount(owners, minlength=nenv)
    if np.any(count > capacity):
        raise ValueError(f'capacity {capacity} too small; need {count.max()} nodes per environment')
    starts = np.cumsum(count) - count
    local = np.arange(len(rows)) - starts[owners]
    rank = np.full(len(first), -1, dtype=np.intp)
    rank[order] = local
    node_key = np.zeros((nenv, capacity, 4), dtype=np.int64)
    node_key[owners, local] = keys[rows, 1:]
    node_index = np.full(weight.shape, -1, dtype=np.intp)
    node_index[active] = rank[inverse[:len(env)]]

    grid_mass = np.zeros((nenv, capacity), dtype=dtype)
    momentum = np.zeros((*grid_mass.shape, 3), dtype=dtype)
    target = env, node_index[active]
    amount = mass[env, particle] * weight[active]
    np.add.at(grid_mass, target, amount)
    np.add.at(momentum, target, amount[:, None] * velocity[env, particle])
    speed = np.zeros_like(momentum)
    np.divide(momentum, grid_mass[..., None], out=speed, where=held(grid_mass)[..., None])
    recovered = mpm_grid_to_particle(speed, node_index, weight, particle_valid, active)
    return ActiveGrid(node_key, node_index, count, revoked, grid_mass, momentum, speed, recovered)
