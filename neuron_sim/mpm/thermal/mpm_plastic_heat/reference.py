"""Small-strain plastic work and conservative MPM heat transfer."""

from math import prod
from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held


class PlasticHeat(NamedTuple):
    dissipation: np.ndarray
    generated_heat: np.ndarray
    grid_capacity: np.ndarray
    grid_heat: np.ndarray
    grid_energy: np.ndarray
    grid_temperature: np.ndarray
    slot_heat: np.ndarray
    particle_heat: np.ndarray
    particle_energy: np.ndarray
    particle_temperature: np.ndarray
    bad_env: np.ndarray


@np.errstate(over='ignore', invalid='ignore', divide='ignore', under='ignore')
def run(plastic_strain_old, plastic_strain, stress, volume, heat_fraction, mass, specific_heat,
        internal_energy, valid, node_index, weight, neighbor_valid, grid_shape) -> PlasticHeat:
    """Use current volume and corrected stress: D = V max(0, stress : delta plastic strain).

    Particle fields are (env, particle), with trailing (3, 3) for tensors (tensor
    shear), or a slot axis for neighbors. heat_fraction broadcasts to particles.
    Energy is total sensible energy in J, not energy per mass. Pass particle_energy
    to the next step. Grid nodes flatten z fastest. Normalize positive valid weights
    and return only the grid temperature rise, preserving old temperature differences.
    Unsupported particles keep their own generated heat. Disabled particles and
    nonpositive mass, specific heat or volume retain energy and report zero temperature.
    Invalid active data rolls back its environment, retaining only input energy.
    A node whose capacity is at or below the smallest normal number of the dtype
    is empty (``mpm_grid_update.static.held``: its reciprocal is inf on the
    device): temperature 0, and its share of the heat stays undelivered.
    """
    dtype = mass.dtype
    tensors = (plastic_strain_old, plastic_strain, stress)
    scalars = (volume, specific_heat, internal_energy)
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (*tensors, *scalars, weight)
    ):
        raise TypeError('expected common float32 or float64 precision')
    if mass.ndim != 2 or any(field.shape != mass.shape for field in (*scalars, valid)):
        raise ValueError('expected (env, particle) fields')
    if any(field.shape != (*mass.shape, 3, 3) for field in tensors):
        raise ValueError('expected (env, particle, 3, 3) tensors')
    if (weight.ndim != 3 or weight.shape[:2] != mass.shape
            or not weight.shape == node_index.shape == neighbor_valid.shape):
        raise ValueError('expected matching (env, particle, neighbor) slots')
    if node_index.dtype.kind not in 'iu' or valid.dtype != np.bool_ or neighbor_valid.dtype != np.bool_:
        raise TypeError('expected integer indices and boolean masks')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 0):
        raise ValueError('expected three nonnegative node counts')
    grid = (len(mass), prod(map(int, shape)))
    fraction = np.broadcast_to(np.asarray(heat_fraction, dtype=dtype), mass.shape)
    active = valid & ~((mass <= 0) | (specific_heat <= 0) | (volume <= 0))
    invalid = (fraction < 0) | (fraction > 1)
    for field in (mass, fraction, *scalars):
        invalid |= ~np.isfinite(field)
    for field in tensors:
        invalid |= ~np.isfinite(field).all(axis=(-2, -1))
    outside = (node_index < 0) | (node_index >= grid[1])
    invalid |= (neighbor_valid & (~np.isfinite(weight) | ((weight > 0) & outside))).any(axis=-1)
    bad = (active & invalid).any(axis=1)
    active &= ~bad[:, None]

    density = np.zeros_like(mass)
    capacity = np.zeros_like(mass)
    generated = np.zeros_like(mass)
    delta = plastic_strain[active] - plastic_strain_old[active]
    density[active] = (stress[active] * delta).sum(axis=(-2, -1))
    work = np.where(active, volume, 0) * np.maximum(density, 0)
    generated[active] = fraction[active] * work[active]
    capacity[active] = mass[active] * specific_heat[active]

    surviving = np.where(active[..., None] & neighbor_valid & (weight > 0), weight, 0)
    total = surviving.sum(axis=-1)
    env, particle, slot = np.nonzero(surviving)
    nodes = (env, node_index[env, particle, slot])
    particles = (env, particle)
    share = surviving[env, particle, slot] / total[particles]
    amount = share * capacity[particles]
    grid_capacity = np.zeros(grid, dtype=dtype)
    heat = np.zeros_like(grid_capacity)
    energy = np.zeros_like(grid_capacity)
    np.add.at(grid_capacity, nodes, amount)
    np.add.at(heat, nodes, share * generated[particles])
    np.add.at(energy, nodes, share * internal_energy[particles])
    energy += heat
    occupied = held(grid_capacity)
    temperature = np.divide(energy, grid_capacity, out=np.zeros_like(energy), where=occupied)
    rise = np.divide(heat, grid_capacity, out=np.zeros_like(heat), where=occupied)
    slot_heat = np.zeros_like(weight)
    slot_heat[env, particle, slot] = amount * rise[nodes]
    received = np.where(total > 0, slot_heat.sum(axis=-1), generated)
    updated = internal_energy.copy()
    changed = received != 0
    updated[changed] += received[changed]
    final = np.divide(updated, capacity, out=np.zeros_like(mass), where=active)
    outputs = (work, generated, grid_capacity, heat, energy, temperature, slot_heat, received)
    bad |= (active & ((capacity == 0) | ~np.isfinite(updated))).any(axis=1)
    for field in (density, capacity, total, *outputs, final):
        bad |= ~np.isfinite(field).all(axis=tuple(range(1, field.ndim)))
    for field in (*outputs, final):
        field[bad] = 0
    updated[bad] = internal_energy[bad]
    return PlasticHeat(*outputs, updated, final, bad)
