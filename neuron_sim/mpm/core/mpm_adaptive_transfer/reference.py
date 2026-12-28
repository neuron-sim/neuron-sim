"""Local adaptive PIC/FLIP grid-to-particle transfer."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection


class Transfer(NamedTuple):
    flip_delta: np.ndarray
    variance: np.ndarray
    flip_ratio: np.ndarray
    pic_velocity: np.ndarray
    flip_velocity: np.ndarray
    velocity: np.ndarray
    position: np.ndarray
    kinetic_delta: np.ndarray
    updated: np.ndarray


def mpm_adaptive_transfer(position, mass, velocity, node_index, weight, particle_valid, neighbor_valid, fixed,
                          grid_mass, grid_velocity_before, grid_velocity_after, dt,
                          flip_min=0., flip_max=1.) -> Transfer:
    """Transfer two same-step grid snapshots in the particle velocity frame.

    Particle scalars are (env, particle), grid scalars (env, node); vectors
    append xyz. Indices, weights and neighbor_valid append a particle slot
    axis. Real fields share precision. dt is scalar or per environment.

    Normalize positive weights over valid positive-mass nodes. For nodal
    changes after - before, let d be their weighted mean and V their weighted
    mean squared distance from d. Clip |d|² / (|d|² + V) to the supplied
    FLIP bounds (scalar or broadcastable to particle shape). Coherent or
    zero changes use flip_max; cancelling nonzero changes use flip_min.
    kinetic_delta is the signed particle kinetic energy change in this frame.
    Invalid, fixed, nonpositive-mass or unsupported particles retain state
    with zero diagnostics and candidates, and updated=False. A particle is
    unsupported when its weight total is at or below the smallest normal
    number of the dtype (``mpm_grid_update.static.held``: the reciprocal of
    such a total is inf on the device); a change power |d|² + V at or below
    it counts as zero.
    """
    movable = particle_valid & ~fixed & (mass > 0)
    env, particle, slot = np.nonzero(movable[..., None] & neighbor_valid & (weight > 0))
    node = node_index[env, particle, slot]
    if np.any(node < 0) or np.any(node >= grid_mass.shape[1]):
        raise IndexError('active node index outside grid')
    keep = grid_mass[env, node] > 0
    env, particle, slot, node = env[keep], particle[keep], slot[keep], node[keep]
    index = env, particle
    weights = weight[env, particle, slot]
    total = np.zeros_like(mass)
    np.add.at(total, index, weights)
    updated = held(total)

    def average(samples):
        result = np.zeros((*mass.shape, *samples.shape[1:]), dtype=velocity.dtype)
        factor = weights if samples.ndim == 1 else weights[:, None]
        np.add.at(result, index, factor * samples)
        divisor = total[updated] if samples.ndim == 1 else total[updated, None]
        result[updated] /= divisor
        result[~updated] = 0
        return result

    after = grid_velocity_after[env, node]
    change = after - grid_velocity_before[env, node]
    pic = average(after)
    delta = average(change)
    variance = average(np.sum((change - delta[index]) ** 2, axis=-1))
    coherent = np.sum(delta[updated] ** 2, axis=-1)
    power = coherent + variance[updated]
    fraction = np.divide(coherent, power, out=np.ones_like(power), where=held(power))
    lower, upper = (np.broadcast_to(np.asarray(bound, dtype=velocity.dtype), mass.shape)[updated]
                    for bound in (flip_min, flip_max))
    if not np.all((0 <= lower) & (lower <= upper) & (upper <= 1)):
        raise ValueError('expected 0 <= flip_min <= flip_max <= 1 for updated particles')
    ratio = np.zeros_like(mass)
    ratio[updated] = np.clip(fraction, lower, upper)
    blend = ratio[updated, None]
    old = velocity[updated]
    flip = np.zeros_like(velocity)
    flip[updated] = old + delta[updated]
    new = (1 - blend) * pic[updated] + blend * flip[updated]
    new_velocity = velocity.copy()
    new_velocity[updated] = new
    new_position = mpm_particle_advection(position, new_velocity, dt, updated)
    kinetic_delta = np.zeros_like(mass)
    kinetic_delta[updated] = 0.5 * mass[updated] * (np.sum(new ** 2, axis=-1) - np.sum(old ** 2, axis=-1))
    return Transfer(delta, variance, ratio, pic, flip, new_velocity, new_position, kinetic_delta, updated)
