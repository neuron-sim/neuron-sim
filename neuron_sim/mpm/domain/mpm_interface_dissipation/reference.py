"""Dissipative interphase drag on a shared MPM grid."""

from itertools import combinations
from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held
from neuron_sim.primitives.vector_math.reference import norm


class InterfaceDissipation(NamedTuple):
    momentum: np.ndarray
    impulse: np.ndarray
    grid_velocity: np.ndarray
    pair_heat: np.ndarray
    phase_heat: np.ndarray
    temperature_delta: np.ndarray
    velocity: np.ndarray
    temperature: np.ndarray


def mpm_interface_dissipation(
    mass, momentum, capacity, impulse_limit, velocity, temperature, material,
    node_index, weight, particle_valid, neighbor_valid,
) -> InterfaceDissipation:
    """Sweep unordered phase pairs once per node, then gather FLIP and thermal increments.

    Mass and total heat capacity are (env, node, phase); momentum appends xyz.
    The nonnegative impulse cap broadcasts to (env, node). Isotropic drag stops
    at equal velocity. Split each kinetic loss in proportion to the two heat
    capacities; skip pairs with no heat sink or either mass absent. A mass or
    heat capacity at or below the smallest normal number of the dtype counts as
    absent (``mpm_grid_update.static.held``: its reciprocal is inf on the
    device): such a node has velocity 0 and no temperature change. pair_heat
    packs (0,1), (0,2), ..., (1,2), ... on its last axis in sweep order.

    Particle fields are (env, particle), with xyz for velocity and a slot axis
    for neighbors. Use the same positive weights as the mass/capacity scatter,
    without renormalizing. Real arrays share precision. Inputs are not modified.
    """
    limit = np.broadcast_to(np.asarray(impulse_limit, dtype=mass.dtype), mass.shape[:2])
    if not np.all(limit >= 0) or not np.all(capacity >= 0):
        raise ValueError('expected nonnegative impulse limit and heat capacity')
    occupied = held(mass)
    updated = momentum.copy()
    grid_velocity = np.zeros_like(momentum)
    grid_velocity[occupied] = momentum[occupied] / mass[occupied, None]
    phases = mass.shape[-1]
    pair_heat = np.zeros((*mass.shape[:2], phases * (phases - 1) // 2), dtype=mass.dtype)
    phase_heat = np.zeros_like(capacity)
    for pair, (first, second) in enumerate(combinations(range(phases), 2)):
        total = capacity[..., first] + capacity[..., second]
        env, node = np.nonzero(occupied[..., first] & occupied[..., second] & held(total) & (limit > 0))
        left, right = (env, node, first), (env, node, second)
        relative = grid_velocity[left] - grid_velocity[right]
        speed = norm(relative)
        small = np.minimum(mass[left], mass[right])
        large = np.maximum(mass[left], mass[right])
        reduced = small / (1 + small / large)
        scale = np.minimum(reduced, limit[env, node] / np.where(speed > 0, speed, 1))
        transfer = scale[:, None] * relative

        loss = np.zeros_like(speed)
        for index, change in ((left, -transfer), (right, transfer)):
            before = updated[index]
            after = before + change
            new_velocity = after / mass[index][:, None]
            loss += 0.5 * np.sum((before - after) * (grid_velocity[index] + new_velocity), axis=-1)
            updated[index] = after
            grid_velocity[index] = new_velocity
        heat = np.maximum(loss, 0)
        pair_heat[env, node, pair] = heat
        for index in (left, right):
            phase_heat[index] += heat * (capacity[index] / total[env, node])

    impulse = np.zeros_like(momentum)
    impulse[occupied] = updated[occupied] - momentum[occupied]
    delta = np.zeros_like(capacity)
    np.divide(phase_heat, capacity, out=delta, where=held(capacity))
    env, particle, slot = np.nonzero(particle_valid[..., None] & neighbor_valid & (weight > 0))
    node = node_index[env, particle, slot]
    phase = material[env, particle]
    if np.any((node < 0) | (node >= mass.shape[1])):
        raise IndexError('active node index outside grid')
    if np.any((phase < 0) | (phase >= phases)):
        raise IndexError('active material outside grid')
    keep = occupied[env, node, phase]
    grid = env[keep], node[keep], phase[keep]
    target = env[keep], particle[keep]
    coefficient = weight[env[keep], particle[keep], slot[keep]]
    velocity_gain = np.zeros_like(velocity)
    temperature_gain = np.zeros_like(temperature)
    np.add.at(velocity_gain, target, coefficient[:, None] * (impulse[grid] / mass[grid][:, None]))
    np.add.at(temperature_gain, target, coefficient * delta[grid])
    new_velocity = velocity.copy()
    new_temperature = temperature.copy()
    np.add(velocity, velocity_gain, out=new_velocity, where=velocity_gain != 0)
    np.add(temperature, temperature_gain, out=new_temperature, where=temperature_gain != 0)
    return InterfaceDissipation(updated, impulse, grid_velocity, pair_heat, phase_heat, delta,
                                new_velocity, new_temperature)
