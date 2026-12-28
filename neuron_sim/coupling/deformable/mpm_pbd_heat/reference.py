"""Conservative thermal exchange between MPM particles and bound PBD points."""

from collections import namedtuple
from math import prod
from typing import NamedTuple

import numpy as np

from neuron_sim.coupling.deformable.mpm_pbd_heat.static import BINDING
from neuron_sim.mpm.core.mpm_grid_update.static import held
from neuron_sim.mpm.thermal.mpm_heat_capacity_curve import reference as mpm_heat_capacity_curve
from neuron_sim.pbd.material.pbd_thermal_strain.reference import pbd_thermal_strain

AttachmentHeat = namedtuple('AttachmentHeat', BINDING.writes)


def _slots(ids, valid):
    slots = {int(ids[index]): index for index in np.flatnonzero(valid)}
    if len(slots) != valid.sum():
        raise ValueError('duplicate live identity')
    return slots


def run_attached(timestep, particle_id, particle_valid, mass, specific_enthalpy, material,
                 knot_temperature, specific_heat, reference_enthalpy,
                 node_id, node_valid, node_temperature, capacity, fixed_temperature, position, inv_mass,
                 segment_id, segment_valid, endpoint_id, original_length, rest_length, reference_temperature,
                 expansion, compliance, attached, attachment_particle_id, attachment_segment_id, weights,
                 conductance) -> AttachmentHeat:
    """Explicit exchange followed by one ordered XPBD sweep on supplied positions.

    Particle, node, segment and attachment fields have shape (E,P/N/S/A);
    endpoint IDs and weights append 2, positions append 3. IDs are local to
    each environment; negative, missing or disabled IDs cannot bind. Detaching
    disables heat only. Curves (material,knot) start at reference_enthalpy
    (per material). Inactive particles keep h and report zero temperature.

    Positive exchange goes to PBD. Reduce attachment heat by particle and
    weighted endpoint before updating either side. node_heat is gross input;
    compensation = -node_heat at thermostats, zero elsewhere. external_heat
    sums compensation over nodes only (positive adds energy to the system).
    Zero inverse mass locks position only. Caller chooses a stable scalar dt.
    """
    dtype = mass.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive finite scalar timestep')
    groups = ((particle_id, particle_valid, mass, material, specific_enthalpy),
              (node_id, node_valid, node_temperature, capacity, fixed_temperature, inv_mass),
              (segment_id, segment_valid, original_length, rest_length, reference_temperature, expansion, compliance),
              (attached, attachment_particle_id, attachment_segment_id, conductance))
    for first, *others in groups:
        if first.ndim != 2 or len(first) != len(mass) or any(field.shape != first.shape for field in others):
            raise ValueError('expected matching environment and slot axes')
    if (position.shape != (*node_id.shape, 3) or endpoint_id.shape != (*segment_id.shape, 2)
            or weights.shape != (*attached.shape, 2)):
        raise ValueError('expected xyz positions and pairs of endpoints and weights')
    ids = (particle_id, node_id, segment_id, endpoint_id, attachment_particle_id, attachment_segment_id, material)
    masks = (particle_valid, node_valid, fixed_temperature, segment_valid, attached)
    if any(field.dtype.kind not in 'iu' for field in ids) or any(mask.dtype != np.bool_ for mask in masks):
        raise TypeError('expected integer identities/material and boolean masks')
    reals = (specific_enthalpy, node_temperature, capacity, position, inv_mass, original_length, rest_length,
             reference_temperature, expansion, compliance, weights, conductance, knot_temperature, specific_heat,
             reference_enthalpy)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in reals):
        raise TypeError('expected common float32 or float64')
    particles = particle_valid & (particle_id >= 0) & (mass > 0)
    nodes = node_valid & (node_id >= 0)
    free = nodes & ~fixed_temperature
    if (not np.isfinite(node_temperature[nodes]).all() or not np.isfinite(capacity[free]).all()
            or np.any(capacity[free] <= 0) or not np.isfinite(mass[particle_valid & (particle_id >= 0)]).all()):
        raise ValueError('invalid thermal state')
    if (knot_temperature.ndim != 2 or knot_temperature.shape[1] < 2
            or reference_enthalpy.shape != (len(knot_temperature),)):
        raise ValueError('expected material curves and first-knot enthalpies')
    rows = material[particles]
    if np.any(rows < 0) or np.any(rows >= len(knot_temperature)):
        raise ValueError('invalid material')
    base = np.zeros_like(mass)
    base[particles] = knot_temperature[rows, 0]

    def recover(enthalpy):
        increment = np.zeros_like(mass)
        increment[particles] = enthalpy[particles] - reference_enthalpy[rows]
        return mpm_heat_capacity_curve.run(
            np.ones_like(mass), base, increment, material, particles, knot_temperature, specific_heat,
            knot_temperature[:, 0], reference_enthalpy).particle_temperature

    initial = recover(specific_enthalpy)
    active = np.zeros_like(attached)
    point = np.zeros_like(conductance)
    exchange = np.zeros_like(conductance)
    particle_heat = np.zeros_like(mass)
    node_heat = np.zeros_like(capacity)
    effective = rest_length.copy()
    projected = position.copy()
    multiplier = np.zeros_like(rest_length)
    reaction = np.zeros_like(position)
    temperature = node_temperature.copy()
    for env in range(len(mass)):
        particle = _slots(particle_id[env], particles[env])
        node = _slots(node_id[env], nodes[env])
        segment = _slots(segment_id[env], segment_valid[env] & (segment_id[env] >= 0))
        ends = {}
        for edge in segment.values():
            left, right = endpoint_id[env, edge]
            if left in node and right in node and left != right:
                ends[edge] = (node[left], node[right])
        for slot in np.flatnonzero(attached[env]):
            source = particle.get(attachment_particle_id[env, slot])
            edge = segment.get(attachment_segment_id[env, slot])
            if source is None or edge not in ends:
                continue
            pair = list(ends[edge])
            bary = weights[env, slot]
            rate = conductance[env, slot]
            if (not np.isfinite(bary).all() or np.any(bary < 0) or abs(bary.sum() - 1) > 2 * np.finfo(dtype).eps
                    or not np.isfinite(rate) or rate < 0):
                raise ValueError('invalid attachment weights or conductance')
            active[env, slot] = True
            point[env, slot] = bary @ node_temperature[env, pair]
            heat = dt * rate * (initial[env, source] - point[env, slot])
            exchange[env, slot] = heat
            particle_heat[env, source] -= heat
            node_heat[env, pair] += bary * heat

        change = free[env] & (node_heat[env] != 0)
        temperature[env, change] += node_heat[env, change] / capacity[env, change]
        if not ends:
            continue
        batch = slice(env, env + 1)
        edges = list(ends)
        fields = (original_length, rest_length, reference_temperature, expansion, compliance)
        step = pbd_thermal_strain(dt, position[batch], position[batch], inv_mass[batch], temperature[batch],
                                  *(field[batch, edges] for field in fields), np.asarray(list(ends.values())),
                                  nodes[batch], segment_valid[batch, edges], 1)
        effective[env, edges] = step.effective_length[0]
        multiplier[env, edges] = step.multiplier[0]
        projected[env, nodes[env]] = step.position[0, nodes[env]]
        reaction[env] = step.reaction[0]

    enthalpy = _update(specific_enthalpy, particle_heat, mass)
    compensation = np.where(fixed_temperature & (node_heat != 0), -node_heat, 0)
    return AttachmentHeat(active, point, exchange, particle_heat, enthalpy, recover(enthalpy), node_heat,
                          compensation, compensation.sum(axis=1), temperature, effective, projected,
                          multiplier, reaction)


class HeatExchange(NamedTuple):
    grid_capacity: np.ndarray
    grid_heat: np.ndarray
    grid_temperature: np.ndarray
    local_temperature: np.ndarray
    point_temperature: np.ndarray
    exchange: np.ndarray
    grid_delta: np.ndarray
    grid_temperature_new: np.ndarray
    particle_heat: np.ndarray
    temperature: np.ndarray
    pbd_heat: np.ndarray
    pbd_temperature: np.ndarray
    reaction: np.ndarray
    no_response: np.ndarray


def _support(active, index, weight, mask, count, occupied=None):
    if weight.ndim != 3 or weight.shape[:2] != active.shape or not (index.shape == weight.shape == mask.shape):
        raise ValueError('expected matching (env, item, neighbor) slots')
    if index.dtype.kind not in 'iu' or mask.dtype != np.bool_:
        raise TypeError('expected integer grid indices and boolean neighbor masks')
    env, item, slot = np.nonzero(active[..., None] & mask & (weight > 0))
    node = index[env, item, slot]
    if np.any(node < 0) or np.any(node >= count):
        raise IndexError('active neighbor outside grid')
    values = weight[env, item, slot]
    if occupied is not None:
        keep = occupied[env, node]
        env, item, node, values = env[keep], item[keep], node[keep], values[keep]
    total = np.zeros(active.shape, dtype=weight.dtype)
    np.add.at(total, (env, item), values)
    return (env, item), (env, node), values / total[env, item]


def _update(temperature, heat, capacity):
    result = temperature.copy()
    changed = heat != 0
    result[changed] += heat[changed] / capacity[changed]
    return result


def run(mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid, grid_shape,
        pbd_capacity, pbd_temperature, pbd_valid, fixed, bindings, weights, point_valid,
        point_index, point_weight, point_neighbor_valid, resistance, dt) -> HeatExchange:
    """One explicit step with current particle and material-point grid stencils.

    MPM (E,P) and point (E,C) slots append a neighbor axis; grid is z-fastest.
    Each point binds PBD nodes (E,N) via indices (C,B) and weights (E,C,B).
    Both stencils normalize surviving positive weights; points skip empty nodes.
    All points sample before any commits. Positive exchange is dt/R times the
    grid minus bound temperature, delivered to PBD. Fixed nodes sample at their
    input temperature and receive reaction instead of pbd_heat. The caller
    chooses a stable scalar or per-environment dt and refreshes moving slots.
    A grid node whose capacity is at or below the smallest normal number of the
    dtype is empty (``mpm_grid_update.static.held``: its reciprocal is inf on the
    device).
    """
    dtype = mass.dtype
    real = (specific_heat, temperature, weight, pbd_capacity, pbd_temperature, weights, point_weight, resistance)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in real):
        raise TypeError('expected matching float32 or float64 fields')
    if any(mask.dtype != np.bool_ for mask in (valid, pbd_valid, fixed, point_valid)):
        raise TypeError('expected boolean masks')
    if bindings.ndim != 2 or bindings.dtype.kind not in 'iu':
        raise TypeError('expected integer (point, binding) indices')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 0):
        raise ValueError('expected three nonnegative grid dimensions')
    if mass.ndim != 2 or not (mass.shape == specific_heat.shape == temperature.shape == valid.shape):
        raise ValueError('expected matching MPM particle fields')
    if (pbd_capacity.ndim != 2 or len(pbd_capacity) != len(mass)
            or not (pbd_capacity.shape == pbd_temperature.shape == pbd_valid.shape == fixed.shape)
            or weights.shape != (len(mass), *bindings.shape)
            or not (point_valid.shape == resistance.shape == weights.shape[:2])):
        raise ValueError('inconsistent PBD node or material point shapes')
    if np.any(bindings < 0) or np.any(bindings >= pbd_capacity.shape[1]):
        raise IndexError('binding outside PBD nodes')
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(mass),))
    if np.any(dt < 0) or not np.isfinite(dt).all():
        raise ValueError('expected finite nonnegative dt')
    usable = pbd_valid & (fixed | (pbd_capacity > 0))
    enabled = point_valid & usable[:, bindings].all(axis=-1)
    bary = weights[enabled]
    if (not np.isfinite(bary).all() or np.any(bary < 0)
            or np.any(abs(bary.sum(axis=-1) - 1) > bindings.shape[1] * np.finfo(dtype).eps)):
        raise ValueError('expected nonnegative barycentric weights summing to one')
    if not np.isfinite(resistance[enabled]).all() or np.any(resistance[enabled] <= 0):
        raise ValueError('expected finite positive resistance')

    count = prod(map(int, shape))
    active = valid & (mass > 0) & (specific_heat > 0)
    particles, grid, fraction = _support(active, node_index, weight, neighbor_valid, count)
    capacity = np.zeros((len(mass), count), dtype=dtype)
    heat = np.zeros_like(capacity)
    particle_capacity = mass * specific_heat
    contribution = fraction * particle_capacity[particles]
    np.add.at(capacity, grid, contribution)
    np.add.at(heat, grid, contribution * temperature[particles])
    occupied = held(capacity)
    initial = np.divide(heat, capacity, out=np.zeros_like(heat), where=occupied)

    points, samples, coeff = _support(enabled, point_index, point_weight, point_neighbor_valid, count, occupied)
    local = np.zeros_like(resistance)
    np.add.at(local, points, coeff * initial[samples])
    supported = np.zeros_like(point_valid)
    supported[points] = True
    env, row = np.nonzero(supported)
    nodes = env[:, None], bindings[row]
    bound = np.zeros_like(local)
    bound[supported] = (weights[supported] * pbd_temperature[nodes]).sum(axis=-1)
    exchange = np.zeros_like(local)
    exchange[supported] = dt[env] * (local[supported] - bound[supported]) / resistance[supported]
    grid_delta = np.zeros_like(heat)
    np.add.at(grid_delta, samples, -coeff * exchange[points])
    received = np.zeros_like(pbd_capacity)
    np.add.at(received, nodes, weights[supported] * exchange[supported, None])
    reaction = np.where(fixed, received, 0)
    pbd_heat = np.where(fixed, 0, received)

    delta = np.divide(grid_delta, capacity, out=np.zeros_like(heat), where=occupied)
    particle_heat = np.zeros_like(mass)
    np.add.at(particle_heat, particles, contribution * delta[grid])
    return HeatExchange(capacity, heat, initial, local, bound, exchange, grid_delta, initial + delta,
                        particle_heat, _update(temperature, particle_heat, particle_capacity), pbd_heat,
                        _update(pbd_temperature, pbd_heat, pbd_capacity), reaction, ~supported)
