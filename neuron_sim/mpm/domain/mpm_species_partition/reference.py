"""Finite-rate interphase partition of one species on a two-material MPM grid."""

from math import prod
from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held
from neuron_sim.mpm.domain.mpm_species_transport.reference import _ratio


class SpeciesPartition(NamedTuple):
    grid_mass: np.ndarray
    grid_species: np.ndarray
    grid_fraction: np.ndarray
    interface: np.ndarray
    flux: np.ndarray
    grid_change: np.ndarray
    grid_species_new: np.ndarray
    particle_fraction: np.ndarray


def interface_nodes(grid_shape):
    """Return phase-0 and phase-1 node indices for each candidate edge, z fastest."""
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 0):
        raise ValueError('expected three nonnegative grid dimensions')
    nodes = np.arange(prod(map(int, shape))).reshape(grid_shape)
    pairs = [(nodes.ravel(), nodes.ravel())]
    for axis in range(3):
        lines = np.moveaxis(nodes, axis, 0)
        low, high = lines[:-1].ravel(), lines[1:].ravel()
        pairs.extend(((low, high), (high, low)))
    return np.concatenate(pairs, axis=1)


def _parameter(value, mass):
    value = np.asarray(value, dtype=mass.dtype)
    if value.shape not in ((), (len(mass),)) or not np.isfinite(value).all() or np.any(value < 0):
        raise ValueError('expected a finite nonnegative scalar or per-environment vector')
    return np.broadcast_to(value, (len(mass),))[:, None]


def _exchange(mass, species, concentration, nodes, partition_ratio, rate):
    env = np.arange(len(mass))[:, None]
    left, right = (env, nodes[0], 0), (env, nodes[1], 1)
    interface = held(mass[left]) & held(mass[right])
    drive = partition_ratio * concentration[left] - concentration[right]
    request = np.where(interface, rate * drive, 0)
    outgoing = np.zeros_like(mass)
    incoming = np.zeros_like(mass)
    for endpoint, demand in ((left, request), (right, -request)):
        np.add.at(outgoing, endpoint, np.maximum(demand, 0))
        np.add.at(incoming, endpoint, np.maximum(-demand, 0))
    supply = _ratio(species, outgoing)
    room = _ratio(mass - species, incoming)
    scale = np.where(request > 0, np.minimum(supply[left], room[right]),
                     np.minimum(supply[right], room[left]))
    flux = request * np.minimum(scale, 1)
    change = np.zeros_like(mass)
    np.add.at(change, left, -flux)
    np.add.at(change, right, flux)
    return interface, flux, change


def run(mass, fraction, material, valid, node_index, weight, neighbor_valid,
        grid_shape, partition_ratio, transfer_coefficient, dt) -> SpeciesPartition:
    """Advance one explicit step without mutating inputs or retaining grid state.

    Particle fields are (env, particle); slots append a neighbor axis. Only
    valid positive-mass particles with valid positive weights contribute.
    Normalize surviving weights per particle. Grid fields are (env, node, 2).
    Interface and flux are (env, edge) in interface_nodes order: both phases
    must occupy their respective endpoints at the same node or across a face.
    Positive flux is mass transferred from 0 to 1. Request dt*k*(K*c0-c1)
    with positive partition ratio K, nonnegative coefficient k and dt, each
    scalar or per environment. Outgoing and incoming edges share initial stock
    and free capacity respectively; incoming mass cannot fund this step.

    Apportion net losses by deposited species and gains by unfilled mass.
    Unsupported particles keep their fraction. Feed particle_fraction back
    with current slots; reset selected environments by replacing their input
    rows before the next call. No other environments are affected. A node phase
    of mass at or below the smallest normal number of the dtype is empty
    (``mpm_grid_update.static.held``): fraction 0, no interface; a stock, room
    or edge total that small gives no ratio (its reciprocal is inf on the
    device).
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
    nodes = interface_nodes(grid_shape)
    count = prod(map(int, grid_shape))
    ratio = _parameter(partition_ratio, mass)
    if np.any(ratio <= 0):
        raise ValueError('partition ratio must be positive')
    rate = _parameter(transfer_coefficient, mass) * _parameter(dt, mass)

    active = valid & (mass > 0)
    weights = np.where(active[..., None] & neighbor_valid & (weight > 0), weight, 0)
    env, particle, slot = np.nonzero(weights)
    node = node_index[env, particle, slot]
    phase = material[env, particle]
    if np.any(node < 0) or np.any(node >= count) or np.any(phase < 0) or np.any(phase > 1):
        raise IndexError('active node or material outside grid')
    concentration = fraction[env, particle]
    if not np.all((concentration >= 0) & (concentration <= 1)):
        raise ValueError('active fraction must be in [0, 1]')
    total = weights.sum(axis=-1)[env, particle]
    if not np.isfinite(total).all() or not np.isfinite(mass[env, particle]).all():
        raise ValueError('expected finite active masses and weight sums')
    share = weights[env, particle, slot] / total
    amount = mass[env, particle] * share
    index = env, node, phase
    grid_mass = np.zeros((len(mass), count, 2), dtype=dtype)
    species = np.zeros_like(grid_mass)
    np.add.at(grid_mass, index, amount)
    np.add.at(species, index, amount * concentration)
    initial = _ratio(species, grid_mass)
    interface, flux, change = _exchange(grid_mass, species, initial, nodes, ratio, rate)

    loss = _ratio(np.maximum(-change, 0), species)
    gain = _ratio(np.maximum(change, 0), grid_mass - species)
    delta = (1 - concentration) * gain[index] - concentration * loss[index]
    increment = np.zeros_like(mass)
    np.add.at(increment, (env, particle), share * delta)
    updated = fraction.copy()
    moved = increment != 0
    updated[moved] = np.clip(fraction[moved] + increment[moved], 0, 1)
    remaining = np.clip(species + change, 0, grid_mass)
    return SpeciesPartition(grid_mass, species, initial, interface, flux, change, remaining, updated)
