"""Implicit grey-body radiation on an MPM grid."""

from math import prod
from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held


class RadiativeBoundary(NamedTuple):
    grid_capacity: np.ndarray
    grid_enthalpy: np.ndarray
    grid_temperature: np.ndarray
    grid_area: np.ndarray
    boundary_heat: np.ndarray
    external_heat: np.ndarray
    grid_enthalpy_new: np.ndarray
    grid_temperature_new: np.ndarray
    slot_heat: np.ndarray
    particle_heat: np.ndarray
    particle_enthalpy: np.ndarray
    particle_temperature: np.ndarray
    particle_error: np.ndarray
    grid_error: np.ndarray


def _exchange(initial, ambient, capacity, coefficient):
    """Solve C(T-T0) = k(A^4-T^4); factor the difference to retain small exchanges."""
    lower = np.minimum(initial, ambient)
    upper = np.maximum(initial, ambient)
    for _ in range(32 if initial.dtype == np.float32 else 64):
        trial = lower + (upper - lower) * .5
        coupling = coefficient * (ambient + trial) * (ambient**2 + trial**2)
        below = capacity * (trial - initial) < coupling * (ambient - trial)
        lower = np.where(below, trial, lower)
        upper = np.where(below, upper, trial)
    denominator = capacity + coupling
    fraction = np.divide(coupling, denominator, out=np.zeros_like(coupling), where=held(denominator))
    return trial, (ambient - initial) * fraction


def run(mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid, grid_shape, dt,
        *, area, emissivity, ambient, exposure=1) -> RadiativeBoundary:
    """Advance sensible enthalpy mcT by radiation alone, in SI units (temperatures in K).

    Particle fields are (env, particle), with a trailing slot axis for neighbors.
    Particle surface area and exposed fraction broadcast over particles. Emissivity
    and ambient broadcast over (env, node), z fastest; dt is scalar or per env.
    Invalid physical particle data are flagged and excluded. Bad boundary data
    disable radiation locally. Zero capacity, masked and unsupported particles keep T.
    Shared nodes return only the temperature increment, not the mixed temperature.
    If this would cool any contributor below zero K, split that node's loss by
    initial enthalpy instead. Positive heat enters the particles.
    A capacity at or below the smallest normal number of the dtype is empty
    (``mpm_grid_update.static.held``: its reciprocal is inf on the device): such
    a particle keeps T and scatters nothing; such a node takes its coldest
    contributor's temperature, and exchanges nothing unless capacity plus
    radiative coupling is normal.
    """
    dtype = mass.dtype
    if dtype not in (np.float32, np.float64) or any(
            field.dtype != dtype for field in (specific_heat, temperature, weight)):
        raise TypeError('expected matching float32 or float64 fields')
    if mass.ndim != 2 or not (mass.shape == specific_heat.shape == temperature.shape == valid.shape):
        raise ValueError('expected matching (env, particle) fields')
    if (weight.ndim != 3 or weight.shape[:2] != mass.shape
            or not (weight.shape == node_index.shape == neighbor_valid.shape)):
        raise ValueError('expected matching (env, particle, slot) arrays')
    if node_index.dtype.kind not in 'iu' or valid.dtype != np.bool_ or neighbor_valid.dtype != np.bool_:
        raise TypeError('expected integer indices and boolean masks')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 0):
        raise ValueError('expected three nonnegative node counts')
    grid = (len(mass), prod(map(int, shape)))
    dt = np.broadcast_to(np.asarray(dt, dtype), (len(mass),))[:, None]
    if not np.isfinite(dt).all() or np.any(dt < 0):
        raise ValueError('expected finite nonnegative dt')
    area = np.broadcast_to(np.asarray(area, dtype), mass.shape)
    exposure = np.broadcast_to(np.asarray(exposure, dtype), mass.shape)
    ambient = np.broadcast_to(np.asarray(ambient, dtype), grid)
    emissivity = np.broadcast_to(np.asarray(emissivity, dtype), grid)

    error = valid & ((exposure > 1) | (neighbor_valid & ~np.isfinite(weight)).any(axis=-1))
    for field in (mass, specific_heat, temperature, area, exposure):
        error |= valid & (~np.isfinite(field) | (field < 0))
    active = valid & ~error & (mass > 0) & (specific_heat > 0)
    capacity = np.multiply(mass, specific_heat, out=np.zeros_like(mass), where=active)
    surviving = np.where(held(capacity)[..., None] & neighbor_valid & (weight > 0), weight, 0)
    slots = np.nonzero(surviving)
    env, particle, _ = slots
    index = node_index[slots]
    if np.any(index < 0) or np.any(index >= grid[1]):
        raise IndexError('active slot outside grid')
    nodes = (env, index)
    fraction = surviving[slots] / surviving.sum(axis=-1)[env, particle]
    amount = fraction * capacity[env, particle]
    source = temperature[env, particle]
    total = np.zeros(grid, dtype)
    enthalpy = np.zeros(grid, dtype)
    surface = np.zeros(grid, dtype)
    np.add.at(total, nodes, amount)
    np.add.at(enthalpy, nodes, amount * source)
    np.add.at(surface, nodes, fraction * area[env, particle] * exposure[env, particle])
    initial = np.divide(enthalpy, total, out=np.zeros_like(total), where=held(total))
    coldest = np.full(grid, np.inf, dtype)
    hottest = np.zeros(grid, dtype)
    np.minimum.at(coldest, nodes, source)
    np.maximum.at(hottest, nodes, source)
    initial = np.clip(initial, np.where(total > 0, coldest, 0), hottest)

    bad = (surface > 0) & (~np.isfinite(ambient) | (ambient < 0) | ~np.isfinite(emissivity)
                           | (emissivity < 0) | (emissivity > 1))
    radiating = ~bad & (total > 0) & (surface > 0) & (emissivity > 0) & (dt > 0) & (initial != ambient)
    coefficient = (dt * dtype.type(5.670374419e-8) * surface)[radiating] * emissivity[radiating]
    # a coefficient that underflows to 0 radiates nothing, as on the device: no -0 heat
    radiating[radiating] = coefficient > 0
    coefficient = coefficient[coefficient > 0]
    updated = initial.copy()
    delta = np.zeros_like(total)
    updated[radiating], delta[radiating] = _exchange(
        initial[radiating], ambient[radiating], total[radiating], coefficient)
    heat = total * delta
    limited = coldest + delta < 0
    scale = np.divide(delta, initial, out=np.zeros_like(total), where=limited)
    slot_heat = np.zeros_like(weight)
    slot_heat[slots] = amount * np.where(limited[nodes], source * scale[nodes], delta[nodes])
    received = slot_heat.sum(axis=-1)
    final = temperature.copy()
    changed = received != 0
    final[changed] = np.maximum(0, temperature[changed] + received[changed] / capacity[changed])
    result = np.multiply(capacity, temperature, out=np.zeros_like(mass), where=active) + received
    return RadiativeBoundary(total, enthalpy, initial, surface, heat, heat.sum(axis=1), enthalpy + heat,
                             updated, slot_heat, received, result, final, error, bad)
