"""Conservative transport of a mass fraction on a two-material MPM grid."""

from math import prod
from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held


class SpeciesTransport(NamedTuple):
    grid_mass: np.ndarray
    grid_species: np.ndarray
    grid_fraction: np.ndarray
    grid_change: np.ndarray
    grid_species_new: np.ndarray
    particle_fraction: np.ndarray


def _ratio(amount, capacity):
    """amount / capacity, 0 where the capacity (a node mass, species stock, room or request total) is at or below the
    smallest normal number of the dtype (``mpm_grid_update.static.held``: its reciprocal is inf on the device)."""
    return np.divide(amount, capacity, out=np.zeros_like(amount), where=held(capacity))


def _edges(shape, exchange):
    nodes = np.arange(2 * prod(shape)).reshape(*shape, 2)
    pairs = []
    for axis in range(3):
        lines = np.moveaxis(nodes, axis, 0)
        pairs.append((lines[:-1].ravel(), lines[1:].ravel()))
        if exchange:
            pairs.append((lines[:-1].ravel(), lines[1:, ..., ::-1].ravel()))
    if exchange:
        pairs.append((nodes[..., 0].ravel(), nodes[..., 1].ravel()))
    return np.concatenate(pairs, axis=1)


def _diffuse(mass, species, fraction, shape, exchange, rate):
    left, right = _edges(shape, exchange)
    occupied = held(mass)
    flow = rate * (fraction[:, left] - fraction[:, right])
    flow = np.where(occupied[:, left] & occupied[:, right], flow, 0)
    donor = np.where(flow > 0, left, right)
    receiver = np.where(flow > 0, right, left)
    requested = np.abs(flow)
    env = np.arange(len(mass))[:, None]
    outgoing = np.zeros_like(mass)
    incoming = np.zeros_like(mass)
    np.add.at(outgoing, (env, donor), requested)
    np.add.at(incoming, (env, receiver), requested)
    supply = _ratio(species, outgoing)
    room = _ratio(mass - species, incoming)
    scale = np.minimum(supply[env, donor], room[env, receiver])
    transfer = requested * np.minimum(scale, 1)
    change = np.zeros_like(mass)
    np.add.at(change, (env, donor), -transfer)
    np.add.at(change, (env, receiver), transfer)
    return change


def run(mass, fraction, material, valid, node_index, weight, neighbor_valid,
        grid_shape, diffusivity, dt, *, exchange=False) -> SpeciesTransport:
    """Rebuild the grid from current slots and advance one explicit step.

    Particle fields are (env, particle), slots append a neighbor axis. Positive
    surviving weights are normalized per particle. Grid outputs are (env, node,
    material), z fastest, materials 0 and 1. Exchange adds unlike-material
    pairs at the same node and across faces to the same-material face graph.
    Each pair requests dt * diffusivity * fraction difference (mass units);
    both parameters may be scalar or per environment. All requests share the
    initial donor stock and receiver space, without relaying incoming mass.
    Net losses are apportioned by contributed species, gains by unfilled mass.
    Unsupported particles retain their fraction. Inputs are not modified.
    A node of mass at or below the smallest normal number of the dtype is empty
    (``mpm_grid_update.static.held``): fraction 0, no exchange. A species stock,
    room or request total that small gives no ratio (a subnormal reciprocal is
    inf on the device).
    """
    dtype = mass.dtype
    if dtype not in (np.float32, np.float64) or fraction.dtype != dtype or weight.dtype != dtype:
        raise TypeError('mass, fraction and weight must share float32 or float64 precision')
    if valid.dtype != np.bool_ or neighbor_valid.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    if material.dtype.kind not in 'iu' or node_index.dtype.kind not in 'iu':
        raise TypeError('expected integer material and node indices')
    if mass.ndim != 2 or not mass.shape == fraction.shape == material.shape == valid.shape:
        raise ValueError('expected matching (env, particle) fields')
    if (weight.ndim != 3 or weight.shape[:2] != mass.shape
            or not weight.shape == node_index.shape == neighbor_valid.shape):
        raise ValueError('expected matching (env, particle, neighbor) slots')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 0):
        raise ValueError('expected three nonnegative grid dimensions')
    shape = tuple(map(int, shape))
    count = prod(shape)
    rate = np.ones(len(mass), dtype=dtype)
    for parameter in (dt, diffusivity):
        value = np.asarray(parameter, dtype=dtype)
        if not np.isfinite(value).all() or np.any(value < 0):
            raise ValueError('expected finite nonnegative dt and diffusivity')
        rate *= value

    active = valid & (mass > 0)
    weights = np.where(active[..., None] & neighbor_valid & (weight > 0), weight, 0)
    env, particle, slot = np.nonzero(weights)
    node = node_index[env, particle, slot]
    phase = material[env, particle]
    if np.any(node < 0) or np.any(node >= count) or np.any(phase < 0) or np.any(phase > 1):
        raise IndexError('active node or material outside grid')
    index = (env, 2 * node.astype(np.intp) + phase.astype(np.intp))
    concentration = fraction[env, particle]
    if not np.all((concentration >= 0) & (concentration <= 1)):
        raise ValueError('active fraction must be in [0, 1]')
    share = weights[env, particle, slot] / weights.sum(axis=-1)[env, particle]
    amount = share * mass[env, particle]
    grid_mass = np.zeros((len(mass), 2 * count), dtype=dtype)
    species = np.zeros_like(grid_mass)
    np.add.at(grid_mass, index, amount)
    np.add.at(species, index, amount * concentration)
    initial = _ratio(species, grid_mass)
    change = _diffuse(grid_mass, species, initial, shape, exchange, rate[:, None])

    loss = _ratio(np.maximum(-change, 0), species)
    gain = _ratio(np.maximum(change, 0), grid_mass - species)
    delta = (1 - concentration) * gain[index] - concentration * loss[index]
    increment = np.zeros_like(mass)
    np.add.at(increment, (env, particle), share * delta)
    updated = fraction.copy()
    moved = increment != 0
    updated[moved] = np.clip(fraction[moved] + increment[moved], 0, 1)
    grid = (len(mass), count, 2)
    return SpeciesTransport(grid_mass.reshape(grid), species.reshape(grid), initial.reshape(grid),
                            change.reshape(grid), (species + change).reshape(grid), updated)
