"""Material-resolved MPM enthalpy update for simultaneous boundary requests."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held
from neuron_sim.mpm.thermal.mpm_phase_enthalpy.reference import _phase


class CombinedHeatBoundary(NamedTuple):
    grid_mass: np.ndarray
    grid_enthalpy: np.ndarray
    grid_temperature: np.ndarray
    source_heat: np.ndarray
    fixed_heat: np.ndarray
    boundary_heat: np.ndarray
    external_heat: np.ndarray
    conflict: np.ndarray
    env_conflict: np.ndarray
    grid_enthalpy_new: np.ndarray
    grid_temperature_new: np.ndarray
    slot_heat: np.ndarray
    particle_heat: np.ndarray
    particle_enthalpy: np.ndarray
    particle_temperature: np.ndarray
    liquid_fraction: np.ndarray


def _requests(occupied, heat, fixed, fixed_temperature):
    inputs = np.where(occupied[..., None], heat, 0)
    if not np.isfinite(inputs).all():
        raise ValueError('nonfinite heat on occupied node')
    source = np.sort(inputs, axis=-1).sum(axis=-1)
    if fixed is None and fixed_temperature is None:
        return source, np.zeros_like(occupied), np.zeros_like(source), np.zeros_like(occupied)
    if fixed is None or fixed_temperature is None:
        raise ValueError('supply fixed mask and temperatures together')
    if fixed.dtype != np.bool_ or fixed_temperature.dtype != heat.dtype:
        raise TypeError('expected boolean fixed mask and matching temperature precision')
    if fixed.ndim != 4 or fixed.shape[:-1] != occupied.shape or fixed_temperature.shape != fixed.shape:
        raise ValueError('expected (env, node, material, request)')
    enabled = fixed & occupied[..., None]
    if not np.isfinite(fixed_temperature[enabled]).all():
        raise ValueError('nonfinite fixed temperature')
    pinned = enabled.any(axis=-1)
    target = fixed_temperature.max(axis=-1, where=enabled, initial=-np.inf)
    conflict = (enabled & (fixed_temperature != target[..., None])).any(axis=-1)
    return source, pinned, np.where(pinned, target, 0), conflict


def _target_enthalpy(target, free, capacity, solidus, liquidus, latent):
    width = liquidus - solidus
    fraction = np.divide(target - solidus, width, out=(target > solidus).astype(target.dtype), where=width > 0)
    goal = capacity * target + latent * np.clip(fraction, 0, 1)
    plateau = (width == 0) & (target == solidus)
    return np.where(plateau, np.clip(free, goal, goal + latent), goal)


def run(mass, material, enthalpy, valid, node_index, weight, neighbor_valid, specific_heat,
        solidus, liquidus, latent_heat, heat, *, fixed=None, fixed_temperature=None) -> CombinedHeatBoundary:
    """Settle one interval of signed heat amounts (not powers), positive inward.

    Particle fields are (env, particle), slots append a neighbor axis. Material
    tables are (env, material), with specific heat and latent heat per unit mass.
    Heat is (env, node, material, source); fixed masks and targets instead append
    an independent request axis. Both counts may be zero. Empty nodes ignore all
    requests; a node of mass at or below the smallest normal number of the
    dtype is empty (``mpm_grid_update.static.held``: its reciprocal is inf on
    the device). Sort heat contributions for reproducible sums under reordering.

    source_heat records unconstrained input. In a conflicting environment no
    heat is committed. Otherwise boundary_heat = source_heat + fixed_heat;
    external_heat sums it per environment. At an isothermal phase transition
    choose the nearest admissible enthalpy to minimize thermostat work.
    Return only increments to particles by capacity share within each material.
    Feed particle_enthalpy to the next call; constraints are not persistent.
    A supported particle whose enthalpy is not finite takes no part: it keeps
    its enthalpy, adds nothing to the grid, receives nothing and reports NaN
    temperature and liquid fraction.
    """
    dtype = mass.dtype
    tables = (specific_heat, solidus, liquidus, latent_heat)
    if dtype not in (np.float32, np.float64) or any(
            field.dtype != dtype for field in (enthalpy, weight, heat, *tables)):
        raise TypeError('expected common float32 or float64 precision')
    if mass.ndim != 2 or any(field.shape != mass.shape for field in (material, enthalpy, valid)):
        raise ValueError('expected (env, particle) arrays')
    if (weight.ndim != 3 or weight.shape[:2] != mass.shape
            or not weight.shape == node_index.shape == neighbor_valid.shape):
        raise ValueError('expected matching (env, particle, neighbor) arrays')
    if material.dtype.kind not in 'iu' or node_index.dtype.kind not in 'iu':
        raise TypeError('expected integer indices')
    if valid.dtype != np.bool_ or neighbor_valid.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    if (heat.ndim != 4 or len(heat) != len(mass)
            or any(field.shape != (len(mass), heat.shape[2]) for field in tables)):
        raise ValueError('expected (env, node, material, source) and (env, material) tables')

    active = valid & (mass > 0)
    rows, particles = np.nonzero(active)
    kinds = material[rows, particles]
    if np.any(kinds < 0) or np.any(kinds >= heat.shape[2]):
        raise IndexError('active material outside table')
    active[rows, particles] &= specific_heat[rows, kinds] > 0
    supported = active.copy()
    active &= np.isfinite(enthalpy)
    rows, particles = np.nonzero(active)
    props = rows, material[rows, particles]
    if (any(not np.isfinite(field[active]).all() for field in (mass, enthalpy))
            or any(not np.isfinite(field[props]).all() for field in tables)
            or np.any(solidus[props] > liquidus[props]) or np.any(latent_heat[props] < 0)):
        raise ValueError('invalid particle state or phase properties')
    surviving = np.where(active[..., None] & neighbor_valid & (weight > 0), weight, 0)
    slots = np.nonzero(surviving)
    env, particle, _ = slots
    index = node_index[slots]
    if np.any(index < 0) or np.any(index >= heat.shape[1]):
        raise IndexError('active slot outside grid')
    if not np.isfinite(surviving).all():
        raise ValueError('nonfinite slot weight')
    share = surviving[slots] / surviving.sum(axis=-1)[env, particle]
    nodes = env, index, material[env, particle]
    amount = share * mass[env, particle]
    grid_mass = np.zeros(heat.shape[:-1], dtype)
    initial = np.zeros_like(grid_mass)
    np.add.at(grid_mass, nodes, amount)
    np.add.at(initial, nodes, share * enthalpy[env, particle])

    occupied = held(grid_mass)
    specific, lower, upper, latent = (np.where(occupied, field[:, None, :], 0) for field in tables)
    phase = grid_mass * specific, lower, upper, grid_mass * latent
    temperature, _ = _phase(initial, *phase)
    source, pinned, target, conflict = _requests(occupied, heat, fixed, fixed_temperature)
    rejected = conflict.any(axis=(1, 2))
    commit = ~rejected[:, None, None]
    pinned &= commit
    free = initial + source
    goal = _target_enthalpy(target, free, *phase)
    change = np.where(pinned, goal - initial, np.where(commit, source, 0))
    reaction = np.where(pinned, change - source, 0)
    updated = np.where(pinned, goal, np.where(commit, free, initial))
    final, _ = _phase(updated, *phase)
    final[pinned] = target[pinned]

    slot_heat = np.zeros_like(weight)
    slot_heat[slots] = amount / grid_mass[nodes] * change[nodes]
    received = slot_heat.sum(axis=-1)
    result = enthalpy.copy()
    np.add(result, received, out=result, where=received != 0)
    particle_temperature = np.zeros_like(mass)
    fraction = np.zeros_like(mass)
    particle_temperature[active], fraction[active] = _phase(
        result[active], mass[active] * specific_heat[props], solidus[props], liquidus[props],
        mass[active] * latent_heat[props])
    left_out = supported & ~active
    particle_temperature[left_out] = fraction[left_out] = np.nan
    return CombinedHeatBoundary(grid_mass, initial, temperature, source, reaction, change, change.sum(axis=(1, 2)),
                                conflict, rejected, updated, final, slot_heat, received, result,
                                particle_temperature, fraction)
