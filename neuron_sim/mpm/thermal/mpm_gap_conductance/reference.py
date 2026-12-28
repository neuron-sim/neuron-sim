"""Implicit heat exchange across prescribed signed-gap MPM interfaces."""

from math import prod
from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held


class GapHeat(NamedTuple):
    grid_capacity: np.ndarray
    grid_enthalpy: np.ndarray
    grid_temperature: np.ndarray
    interface_resistance: np.ndarray
    material_resistance: np.ndarray
    conductance: np.ndarray
    interface_heat: np.ndarray
    grid_enthalpy_new: np.ndarray
    grid_temperature_new: np.ndarray
    particle_enthalpy: np.ndarray
    particle_temperature: np.ndarray


def _exchange(capacity, initial, endpoints, conductance, dt):
    """Solve for oriented edge heats, compressing only the incident grid addresses."""
    flow = np.zeros_like(conductance)
    net = np.zeros_like(capacity)
    for env, step in enumerate(dt):
        edges = np.flatnonzero(conductance[env] > 0)
        if not edges.size or step == 0:
            continue
        nodes, columns = np.unique(endpoints[env, edges], return_inverse=True)
        left, right = columns.reshape(-1, 2).T
        incidence = np.zeros((edges.size, nodes.size), dtype=capacity.dtype)
        rows = np.arange(edges.size)
        incidence[rows, left] = -1
        incidence[rows, right] = 1
        inverse = 1 / capacity[env].flat[nodes]
        base = initial[env].flat[nodes]
        matrix = step * ((incidence * inverse) @ incidence.T)
        matrix[rows, rows] += 1 / conductance[env, edges]
        flow[env, edges] = np.linalg.solve(matrix, step * (base[left] - base[right]))
        net[env].flat[nodes] = incidence.T @ flow[env, edges]
    return flow, net


def run(mass, specific_heat, temperature, material, valid, node_index, weight, neighbor_valid,
        grid_shape, nmaterial, interface, gap, area, gap_conductivity, contact_coefficient,
        thickness, conductivity, dt, *, interface_valid=True) -> GapHeat:
    """Advance sensible enthalpy H = m c T, returning heat positive from left to right.

    Particle fields are (env, particle); neighbors append a slot axis. Normalize
    surviving weights per particle. Each interface (env, edge, side, 2) specifies
    two (flat node, material) addresses, z fastest. Edge parameters broadcast to
    (env, edge), thickness and conductivity append a side axis. dt is scalar or
    per environment. For gap > 0 use gap/k; otherwise use 1/h, without history.
    Resistances are in K/W including area. Zero area, missing capacity, disabled
    or identical endpoints give infinite interface resistance and zero transfer.
    Zero thickness costs nothing; zero conductivity through a finite layer insulates.
    A capacity at or below the smallest normal number of the dtype is missing
    (``mpm_grid_update.static.held``: its reciprocal is inf on the device).
    """
    dtype = mass.dtype
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (specific_heat, temperature, weight)
    ):
        raise TypeError('expected common float32 or float64 precision')
    if mass.ndim != 2 or any(field.shape != mass.shape for field in (specific_heat, temperature, material, valid)):
        raise ValueError('expected matching particle fields')
    if (weight.ndim != 3 or weight.shape[:2] != mass.shape
            or not weight.shape == node_index.shape == neighbor_valid.shape):
        raise ValueError('expected matching neighbor slots')
    if any(field.dtype.kind not in 'iu' for field in (node_index, material, interface)):
        raise TypeError('expected integer addresses')
    if any(np.asarray(mask).dtype != np.bool_ for mask in (valid, neighbor_valid, interface_valid)):
        raise TypeError('expected boolean masks')
    shape = np.asarray(grid_shape)
    if (shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 0)
            or not isinstance(nmaterial, (int, np.integer)) or nmaterial < 0):
        raise ValueError('expected nonnegative grid and material counts')
    grid = (len(mass), prod(map(int, shape)), int(nmaterial))
    if interface.ndim != 4 or interface.shape[0] != len(mass) or interface.shape[2:] != (2, 2):
        raise ValueError('expected two (node, material) endpoints per interface')
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(mass),))
    if not np.isfinite(dt).all() or np.any(dt < 0):
        raise ValueError('expected finite nonnegative dt')

    supported = valid & (mass > 0) & (specific_heat > 0)
    weights = np.where(supported[..., None] & neighbor_valid & (weight > 0), weight, 0)
    env, particle, slot = np.nonzero(weights)
    node = node_index[env, particle, slot]
    phase = material[env, particle]
    if np.any(node < 0) or np.any(node >= grid[1]) or np.any(phase < 0) or np.any(phase >= grid[2]):
        raise IndexError('particle address out of range')
    address = (env, node, phase)
    fraction = weights[env, particle, slot] / weights.sum(axis=-1)[env, particle]
    particle_capacity = mass * specific_heat
    amount = fraction * particle_capacity[env, particle]
    capacity = np.zeros(grid, dtype=dtype)
    enthalpy = np.zeros_like(capacity)
    np.add.at(capacity, address, amount)
    np.add.at(enthalpy, address, amount * temperature[env, particle])
    initial = np.divide(enthalpy, capacity, out=np.zeros_like(capacity), where=held(capacity))

    edges = interface.shape[:2]
    batch, index = np.nonzero(np.broadcast_to(interface_valid, edges))
    ends = interface[batch, index]
    if np.any(ends < 0) or np.any(ends >= grid[1:]):
        raise IndexError('interface address out of range')
    endpoints = np.zeros((*edges, 2), dtype=np.intp)
    endpoints[batch, index] = ends[..., 0].astype(np.intp) * grid[2] + ends[..., 1].astype(np.intp)
    occupied = held(capacity[batch[:, None], ends[..., 0], ends[..., 1]])
    active = np.zeros(edges, dtype=bool)
    active[batch, index] = occupied.all(axis=1) & np.any(ends[:, 0] != ends[:, 1], axis=1)

    def parameter(value, side=False):
        field = np.broadcast_to(np.asarray(value, dtype=dtype), (*edges, 2) if side else edges)
        field = np.where(active[..., None] if side else active, field, 0)
        if not np.isfinite(field).all() or np.any(field < 0):
            raise ValueError('expected finite nonnegative thermal parameters')
        return field

    area = parameter(area)
    active &= area > 0
    gap = np.broadcast_to(np.asarray(gap, dtype=dtype), edges)
    if not np.isfinite(gap[active]).all():
        raise ValueError('expected finite signed gap')
    coefficient = np.where(gap > 0, parameter(gap_conductivity), parameter(contact_coefficient))
    surface = np.full(edges, np.inf, dtype=dtype)
    np.divide(np.where(gap > 0, gap, 1), area * coefficient, out=surface, where=active & (coefficient > 0))
    depth = parameter(thickness, side=True)
    bulk = parameter(conductivity, side=True)
    layers = np.full_like(depth, np.inf)
    layers[active[..., None] & (depth == 0)] = 0
    np.divide(depth, area[..., None] * bulk, out=layers, where=active[..., None] & (bulk > 0))
    conductance = 1 / (surface + layers.sum(axis=-1))
    flow, net = _exchange(capacity, initial, endpoints, conductance, dt)
    delta = np.divide(net, capacity, out=np.zeros_like(net), where=held(capacity))
    increment = np.zeros_like(temperature)
    np.add.at(increment, (env, particle), fraction * delta[address])
    updated = temperature.copy()
    updated[increment != 0] += increment[increment != 0]
    return GapHeat(capacity, enthalpy, initial, surface, layers, conductance, flow,
                   enthalpy + net, initial + delta, particle_capacity * updated, updated)
