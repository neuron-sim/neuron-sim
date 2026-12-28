"""Conservative explicit thermal contact between MPM particles and cable arcs."""

from math import prod
from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held


class CableHeat(NamedTuple):
    sample_position: np.ndarray
    sample_capacity: np.ndarray
    sample_temperature: np.ndarray
    sample_heat: np.ndarray
    grid_capacity: np.ndarray
    grid_temperature: np.ndarray
    grid_heat_change: np.ndarray
    node_heat: np.ndarray
    particle_temperature: np.ndarray
    cable_temperature: np.ndarray


def _stencil(index, weight, valid, active, count, occupied=None):
    if weight.ndim != 3 or weight.shape[:2] != active.shape or not index.shape == weight.shape == valid.shape:
        raise ValueError('expected matching (env, point, slot) fields')
    if index.dtype.kind not in 'iu' or valid.dtype != np.bool_:
        raise TypeError('expected integer addresses and boolean masks')
    env, point, slot = np.nonzero(active[..., None] & valid & (weight > 0))
    node = index[env, point, slot]
    if np.any(node < 0) or np.any(node >= count):
        raise IndexError('active slot outside grid')
    value = weight[env, point, slot]
    if occupied is not None:
        keep = occupied[env, node]
        env, point, node, value = env[keep], point[keep], node[keep], value[keep]
    total = np.zeros(active.shape, dtype=weight.dtype)
    np.add.at(total, (env, point), value)
    return env, point, node, value / total[env, point]


def _mean_temperature(target, values, weights, total, occupied=None):
    baseline = np.full_like(total, np.inf)
    np.minimum.at(baseline, target, values)
    occupied = total > 0 if occupied is None else occupied
    baseline[~occupied] = 0
    excess = np.zeros_like(total)
    np.add.at(excess, target, weights * (values - baseline[target]))
    baseline[occupied] += excess[occupied] / total[occupied]
    return baseline


def exchange(mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid, grid_shape,
             position, cable_capacity, cable_temperature, edges, sample_edge, coordinate,
             sample_index, sample_weight, sample_neighbor_valid, length_fraction, resistance, dt,
             sample_valid=True) -> CableHeat:
    """Use current particle and arc stencils supplied by the caller (z fastest).

    Particle and cable fields are (env, point), positions append xyz. Static
    edges[sample_edge] selects the endpoints. Coordinate, engaged fraction of
    current edge length, resistance and sample_valid broadcast to (env, sample).
    Partition the engaged length among samples on the same edge. Positive
    resistance is in K m / W (+inf insulates); dt is scalar or per environment.
    Choose a stable explicit step accounting for all contacts at shared nodes.

    Grid temperatures use local temperature differences so uniform fields
    stay uniform. Sample capacity and temperature interpolate occupied grid
    values before exchange. Sample heat is positive into the cable. Zero capacity
    at any contributing endpoint disables that contact. Feed both updated temperatures
    and refreshed geometry/stencils into the next step. A grid node whose capacity
    is at or below the smallest normal number of the dtype is empty
    (``mpm_grid_update.static.held``: its reciprocal is inf on the device).
    """
    dtype = mass.dtype
    fields = specific_heat, temperature, weight, position, cable_capacity, cable_temperature, sample_weight
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise TypeError('expected matching float32 or float64 states and weights')
    if mass.ndim != 2 or any(field.shape != mass.shape for field in (specific_heat, temperature, valid)):
        raise ValueError('expected particle fields on (env, particle)')
    if (cable_capacity.ndim != 2 or len(cable_capacity) != len(mass) or cable_temperature.shape != cable_capacity.shape
            or position.shape != (*cable_capacity.shape, 3)):
        raise ValueError('expected cable fields on (env, node) and matching xyz positions')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 0):
        raise ValueError('expected three nonnegative node counts')
    count = prod(map(int, shape))
    if edges.ndim != 2 or edges.shape[1] != 2 or sample_edge.ndim != 1:
        raise ValueError('expected edge pairs and one edge index per sample')
    if edges.dtype.kind not in 'iu' or sample_edge.dtype.kind not in 'iu':
        raise TypeError('expected integer cable indices')
    if (np.any(edges < 0) or np.any(edges >= cable_capacity.shape[1]) or np.any(sample_edge < 0)
            or np.any(sample_edge >= len(edges))):
        raise IndexError('invalid cable topology')
    samples = (len(mass), len(sample_edge))
    enabled = np.broadcast_to(sample_valid, samples)
    if valid.dtype != np.bool_ or enabled.dtype != np.bool_:
        raise TypeError('expected boolean activity masks')
    coord, fraction, resistance = (np.broadcast_to(np.asarray(value, dtype=dtype), samples)
                                   for value in (coordinate, length_fraction, resistance))
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(mass),))[:, None]
    if not np.all((coord >= 0) & (coord <= 1) & (fraction >= 0) & (fraction <= 1)):
        raise ValueError('expected coordinates and length fractions in [0, 1]')
    if not np.all(resistance > 0) or not np.all(np.isfinite(dt) & (dt >= 0)):
        raise ValueError('expected positive resistance and finite nonnegative dt')

    live = valid & (mass > 0) & (specific_heat > 0)
    batch, particle, grid, share = _stencil(node_index, weight, neighbor_valid, live, count)
    amount = share * (mass[batch, particle] * specific_heat[batch, particle])
    capacity = np.zeros((len(mass), count), dtype=dtype)
    np.add.at(capacity, (batch, grid), amount)
    occupied = held(capacity)
    initial = _mean_temperature((batch, grid), temperature[batch, particle], amount, capacity, occupied)

    start, end = edges[sample_edge].T
    segment = position[:, end] - position[:, start]
    location = position[:, start] + coord[..., None] * segment
    length = fraction * np.linalg.norm(segment, axis=-1)
    active = (enabled & (length > 0) & ((coord == 1) | (cable_capacity[:, start] > 0))
              & ((coord == 0) | (cable_capacity[:, end] > 0)))
    env, sample, node, basis = _stencil(sample_index, sample_weight, sample_neighbor_valid, active, count, occupied)
    sampled_capacity = np.zeros(samples, dtype=dtype)
    np.add.at(sampled_capacity, (env, sample), basis * capacity[env, node])
    supported = sampled_capacity > 0
    sampled_temperature = _mean_temperature((env, sample), initial[env, node], basis, supported.astype(dtype))
    cable = cable_temperature[:, start] + coord * (cable_temperature[:, end] - cable_temperature[:, start])
    heat = np.zeros_like(sampled_capacity)
    np.multiply(dt * length / resistance, sampled_temperature - cable, out=heat,
                where=supported & np.isfinite(resistance) & (dt > 0))

    node_heat = np.zeros_like(cable_capacity)
    np.add.at(node_heat, (slice(None), start), (1 - coord) * heat)
    np.add.at(node_heat, (slice(None), end), coord * heat)
    change = np.zeros_like(capacity)
    np.add.at(change, (env, node), -basis * heat[env, sample])
    delta = np.divide(change, capacity, out=np.zeros_like(change), where=occupied)
    increment = np.zeros_like(temperature)
    np.add.at(increment, (batch, particle), share * delta[batch, grid])
    particles = temperature.copy()
    particles[increment != 0] += increment[increment != 0]
    updated = cable_temperature.copy()
    changed = node_heat != 0
    updated[changed] += node_heat[changed] / cable_capacity[changed]
    return CableHeat(location, sampled_capacity, sampled_temperature, heat, capacity, initial, change, node_heat,
                     particles, updated)
