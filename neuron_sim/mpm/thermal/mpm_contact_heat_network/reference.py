"""Material-local face conduction and implicit contact heat on an MPM grid."""

from math import prod
from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held
from neuron_sim.mpm.thermal.mpm_heat_transfer.reference import _conduct


class ContactHeat(NamedTuple):
    grid_capacity: np.ndarray
    grid_heat: np.ndarray
    grid_temperature: np.ndarray
    conduction_heat: np.ndarray
    round_temperature: np.ndarray
    round_pair_heat: np.ndarray
    pair_heat: np.ndarray
    contact_heat: np.ndarray
    grid_heat_new: np.ndarray
    grid_temperature_new: np.ndarray
    particle_temperature: np.ndarray
    history: np.ndarray


def _solve(base, capacity, resistance, enabled, dt, rounds):
    """Gauss-Seidel on edge heats q: R_ij q_ij = dt (T_j - T_i), T = base + sum(q)/C."""
    occupied = held(capacity)
    inverse = np.divide(1, capacity, out=np.zeros_like(capacity), where=occupied)
    active = enabled & np.isfinite(resistance) & occupied[..., :, None] & occupied[..., None, :]
    diagonal = np.arange(capacity.shape[-1])
    active[..., diagonal, diagonal] = False
    if not np.array_equal(active, active.swapaxes(-1, -2)):
        raise ValueError('contact must be undirected')
    if np.any(active & ((resistance <= 0) | (resistance != resistance.swapaxes(-1, -2)))):
        raise ValueError('expected symmetric positive contact resistance')
    pair = np.zeros_like(resistance)
    net = np.zeros_like(base)
    temperatures = np.empty((len(base), rounds, *base.shape[1:]), dtype=base.dtype)
    exchanges = np.empty((*temperatures.shape, base.shape[-1]), dtype=base.dtype)
    for sweep in range(rounds):
        for first in range(base.shape[-1]):
            for second in range(first + 1, base.shape[-1]):
                edge = (..., first, second)
                old = pair[edge]
                left = net[..., first] - old
                right = net[..., second] + old
                inv_left, inv_right = inverse[..., first], inverse[..., second]
                gap = base[..., second] - base[..., first] + right * inv_right - left * inv_left
                denominator = resistance[edge] + dt * (inv_left + inv_right)
                flow = np.divide(dt * gap, denominator, out=np.zeros_like(old), where=active[edge])
                pair[edge] = flow
                pair[..., second, first] = -flow
                net[..., first] = left + flow
                net[..., second] = right - flow
        net = pair.sum(axis=-1)
        temperatures[:, sweep] = base + net * inverse
        exchanges[:, sweep] = pair
    return temperatures, exchanges, active


def run(mass, specific_heat, temperature, material, valid, node_index, weight, neighbor_valid,
        grid_shape, resistance, dt, rounds, *, conductance=0, contact=True, history=None, reset=False) -> ContactHeat:
    """Advance one step; input particle fields are (env, particle), slots append a neighbor axis.

    Normalize positive surviving weights. Conduct explicitly within each material
    (scalar, xyz or material-by-xyz conductance), then sweep contact pairs in
    lexicographic order. dt is scalar or per environment. Nodes flatten z first.
    Resistance ends in a square material matrix; it and boolean contact broadcast
    to (env, node, material, material). Ignore diagonal; +inf insulates.
    Pair [i,j] is heat into i from j, not an increment from the previous sweep.
    Round traces insert the sweep axis after env. Feed particle_temperature and
    optional cumulative pair history to the next call. Lost contacts clear their
    history; per-env reset discards prior totals before this step. No warm start.
    A material node whose capacity is at or below the smallest normal number of the
    dtype is empty (``mpm_grid_update.static.held``: its reciprocal is inf on the
    device): no conduction, no contact.
    """
    dtype = mass.dtype
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (temperature, specific_heat, weight)
    ):
        raise TypeError('expected common float32 or float64 precision')
    if mass.ndim != 2 or any(field.shape != mass.shape for field in (specific_heat, temperature, material, valid)):
        raise ValueError('expected (env, particle) fields')
    if (weight.ndim != 3 or weight.shape[:2] != mass.shape
            or not weight.shape == node_index.shape == neighbor_valid.shape):
        raise ValueError('expected matching neighbor slots')
    if material.dtype.kind not in 'iu' or node_index.dtype.kind not in 'iu':
        raise TypeError('expected integer material and node indices')
    if any(np.asarray(mask).dtype != np.bool_ for mask in (valid, neighbor_valid, contact, reset)):
        raise TypeError('expected boolean masks')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 0):
        raise ValueError('expected three nonnegative grid sizes')
    shape = tuple(map(int, shape))
    if not isinstance(rounds, (int, np.integer)) or rounds < 1:
        raise ValueError('expected positive sweep count')
    resistance = np.asarray(resistance, dtype=dtype)
    if resistance.ndim < 2 or resistance.shape[-1] != resistance.shape[-2]:
        raise ValueError('expected square material matrix')
    count = resistance.shape[-1]
    grid = (len(mass), prod(shape), count)
    resistance = np.broadcast_to(resistance, (*grid, count))
    if np.any(np.isnan(resistance) | np.isneginf(resistance)):
        raise ValueError('invalid resistance')
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(mass),))[:, None]
    conductance = np.broadcast_to(np.asarray(conductance, dtype=dtype), (count, 3))
    for field in (dt, conductance):
        if not np.isfinite(field).all() or np.any(field < 0):
            raise ValueError('expected finite nonnegative dt and conductance')

    supported = valid & (mass > 0) & (specific_heat > 0)
    surviving = np.where(supported[..., None] & neighbor_valid & (weight > 0), weight, 0)
    env, particle, slot = np.nonzero(surviving)
    node = node_index[env, particle, slot]
    phase = material[env, particle]
    if np.any(node < 0) or np.any(node >= grid[1]) or np.any(phase < 0) or np.any(phase >= count):
        raise IndexError('active node or material out of range')
    fraction = surviving[env, particle, slot] / surviving.sum(axis=-1)[env, particle]
    amount = fraction * (mass[env, particle] * specific_heat[env, particle])
    capacity = np.zeros(grid, dtype=dtype)
    heat = np.zeros_like(capacity)
    address = (env, node, phase)
    np.add.at(capacity, address, amount)
    np.add.at(heat, address, amount * temperature[env, particle])
    occupied = held(capacity)
    initial = np.divide(heat, capacity, out=np.zeros_like(heat), where=occupied)
    internal = np.zeros_like(heat)
    for index, coefficients in enumerate(conductance):
        internal[..., index] = _conduct(initial[..., index], occupied[..., index], shape, coefficients, dt)
    base = np.divide(heat + internal, capacity, out=np.zeros_like(heat), where=occupied)
    temperatures, exchanges, active = _solve(base, capacity, resistance, contact, dt, rounds)
    pair = exchanges[:, -1]
    net = pair.sum(axis=-1)
    change = internal + net
    delta = np.divide(change, capacity, out=np.zeros_like(change), where=occupied)
    increment = np.zeros_like(temperature)
    np.add.at(increment, (env, particle), fraction * delta[address])
    updated = temperature.copy()
    updated[increment != 0] += increment[increment != 0]
    cumulative = pair.copy()
    if history is not None:
        if history.shape != pair.shape or history.dtype != dtype:
            raise ValueError('expected matching pair history')
        keep = active & ~np.broadcast_to(reset, (len(mass),))[:, None, None, None]
        cumulative[keep] += history[keep]
    return ContactHeat(capacity, heat, initial, internal, temperatures, exchanges, pair, net,
                       heat + change, temperatures[:, -1], updated, cumulative)
