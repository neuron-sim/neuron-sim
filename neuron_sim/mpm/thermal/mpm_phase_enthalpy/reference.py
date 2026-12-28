"""Conservative MPM heat exchange with particle-local phase changes."""

from math import prod
from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held
from neuron_sim.mpm.thermal.mpm_heat_transfer.reference import _conduct


class PhaseEnthalpy(NamedTuple):
    grid_capacity: np.ndarray
    grid_enthalpy: np.ndarray
    grid_temperature: np.ndarray
    conduction_heat: np.ndarray
    boundary_heat: np.ndarray
    grid_enthalpy_new: np.ndarray
    slot_heat: np.ndarray
    particle_heat: np.ndarray
    particle_enthalpy: np.ndarray
    particle_temperature: np.ndarray
    liquid_fraction: np.ndarray


def _phase(enthalpy, capacity, solidus, liquidus, latent):
    """Temperature and liquid fraction of total enthalpy ``m (c T + L f)`` (``capacity`` m c, ``latent`` m L).

    A heat capacity, or a span ``m c (liquidus - solidus) + m L``, at or below the smallest normal number of the
    dtype has no reciprocal (``mpm_grid_update.static.held``; it is inf on the device): off the phase interval the
    temperature (sensible heat over capacity) of such a capacity is 0, as of a capacity of 0, while on the interval
    it is ``solidus + width f`` as for any capacity; such a span is 0 (liquid above ``m c`` solidus).
    """
    lower = capacity * solidus
    width = liquidus - solidus
    span = capacity * width + latent
    span = np.where(held(span), span, 0)
    capable = held(capacity)
    excess = enthalpy - lower
    fraction = np.divide(excess, span, out=(excess > 0).astype(capacity.dtype), where=span > 0)
    fraction = np.clip(fraction, 0, 1)
    sensible = enthalpy - latent * fraction
    temperature = np.divide(sensible, capacity, out=np.zeros_like(capacity), where=capable)
    inside = (excess >= 0) & (excess <= span)
    return np.where(inside, solidus + width * fraction, temperature), fraction


def run(mass, specific_heat, solidus, liquidus, latent_heat, enthalpy, valid, node_index,
        weight, neighbor_valid, grid_shape, conductance, dt, *, boundary_power=0) -> PhaseEnthalpy:
    """Advance total particle H = m(c T + L f); feed particle_enthalpy into the next step.

    Fields are (env, particle), slots append a neighbor axis, grids flatten z first.
    Fraction f ramps linearly between solidus and liquidus, or at fixed temperature
    through the latent interval. With neither interval, equality counts as solid.
    Invalid or nonpositive mass/c particles keep H and report zero T and f.
    Unsupported particles retain their phase. Positive valid slots are normalized.

    Mixed nodes average temperatures by sensible capacity and distribute only net
    heat increments in those same proportions, without equilibrating histories.
    Conductance is scalar or xyz, dt scalar or per environment (explicit step).
    Boundary power broadcasts over occupied nodes, positive into the system.
    A node whose capacity is at or below the smallest normal number of the dtype
    is empty (``mpm_grid_update.static.held``: its reciprocal is inf on the
    device): temperature 0, no exchange.
    A supported particle whose enthalpy is not finite takes no part: it keeps
    its enthalpy, scatters and receives nothing, and reports NaN T and f, so the
    other particles of its environment step as if it were not valid.
    """
    dtype = mass.dtype
    fields = (specific_heat, solidus, liquidus, latent_heat, enthalpy)
    if dtype not in (np.float32, np.float64) or any(value.dtype != dtype for value in (*fields, weight)):
        raise TypeError('expected common float32 or float64 precision')
    if mass.ndim != 2 or any(value.shape != mass.shape for value in (*fields, valid)):
        raise ValueError('expected (env, particle) fields')
    if (weight.ndim != 3 or weight.shape[:2] != mass.shape
            or not weight.shape == node_index.shape == neighbor_valid.shape):
        raise ValueError('expected matching (env, particle, neighbor) slots')
    if node_index.dtype.kind not in 'iu' or valid.dtype != np.bool_ or neighbor_valid.dtype != np.bool_:
        raise TypeError('expected integer indices and boolean masks')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 0):
        raise ValueError('expected three nonnegative node counts')
    shape = tuple(map(int, shape))
    grid = (len(mass), prod(shape))
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(mass),))[:, None]
    conductance = np.broadcast_to(np.asarray(conductance, dtype=dtype), (3,))
    power = np.broadcast_to(np.asarray(boundary_power, dtype=dtype), grid)
    for value in (dt, conductance):
        if not np.isfinite(value).all() or np.any(value < 0):
            raise ValueError('expected finite nonnegative dt and conductance')

    supported = valid & (mass > 0) & (specific_heat > 0)
    active = supported & np.isfinite(enthalpy)
    if (any(not np.isfinite(value[active]).all() for value in (mass, *fields))
            or np.any(active & ((solidus > liquidus) | (latent_heat < 0)))):
        raise ValueError('expected finite state, ordered phase interval and nonnegative latent heat')
    capacity = np.where(active, mass * specific_heat, 0)
    material = (capacity, np.where(active, solidus, 0), np.where(active, liquidus, 0),
                np.where(active, mass * latent_heat, 0))
    initial, _ = _phase(np.where(active, enthalpy, 0), *material)
    surviving = np.where(active[..., None] & neighbor_valid & (weight > 0), weight, 0)
    env, particle, slot = np.nonzero(surviving)
    index = node_index[env, particle, slot]
    if np.any(index < 0) or np.any(index >= grid[1]):
        raise IndexError('active slot outside grid')
    share = surviving[env, particle, slot] / surviving.sum(axis=-1)[env, particle]
    amount = share * capacity[env, particle]
    nodes = (env, index)
    total = np.zeros(grid, dtype=dtype)
    energy = np.zeros_like(total)
    temperature = np.zeros_like(total)
    np.add.at(total, nodes, amount)
    np.add.at(energy, nodes, share * enthalpy[env, particle])
    np.add.at(temperature, nodes, amount * initial[env, particle])
    occupied = held(total)
    np.divide(temperature, total, out=temperature, where=occupied)
    internal = _conduct(temperature, occupied, shape, conductance, dt)
    external = np.where(occupied, dt * power, 0)
    change = internal + external
    slot_heat = np.zeros_like(weight)
    slot_heat[env, particle, slot] = amount / total[nodes] * change[nodes]
    received = slot_heat.sum(axis=-1)
    updated = enthalpy.copy()
    np.add(updated, received, out=updated, where=received != 0)
    final, fraction = _phase(np.where(active, updated, 0), *material)
    left_out = supported & ~active
    final[left_out] = fraction[left_out] = np.nan
    return PhaseEnthalpy(total, energy, temperature, internal, external, energy + change,
                         slot_heat, received, updated, final, fraction)
