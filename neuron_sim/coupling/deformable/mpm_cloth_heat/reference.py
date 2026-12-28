"""Cloth exchange with a quadratic MPM grid or directly with particle enthalpy."""

from collections import namedtuple
from math import prod
from typing import NamedTuple

import numpy as np

from neuron_sim.coupling.deformable.mpm_cloth_heat.static import BINDING
from neuron_sim.mpm.core.mpm_grid_update.static import held

from neuron_sim.primitives.vector_math.reference import norm
from neuron_sim.mpm.thermal.mpm_heat_capacity_curve.reference import run as calorimetry
from neuron_sim.mpm.core.mpm_quadratic_transfer.reference import _stencil


class ClothHeat(NamedTuple):
    grid_capacity: np.ndarray
    grid_heat: np.ndarray
    grid_temperature: np.ndarray
    sample_position: np.ndarray
    sample_area: np.ndarray
    sample_grid_temperature: np.ndarray
    sample_cloth_temperature: np.ndarray
    sample_heat: np.ndarray
    grid_heat_change: np.ndarray
    node_heat: np.ndarray
    grid_temperature_new: np.ndarray
    cloth_temperature: np.ndarray
    particle_temperature: np.ndarray


def _normalized(weight, axis=-1):
    total = weight.sum(axis=axis, keepdims=True)
    return weight / np.where(total > 0, total, 1)


def _per_capacity(value, capacity, occupied=None):
    occupied = capacity > 0 if occupied is None else occupied
    return np.divide(value, capacity, out=np.zeros_like(capacity), where=occupied)


def mpm_cloth_heat(
    position, mass, specific_heat, temperature, valid, origin, spacing, grid_shape,
    cloth_position, cloth_capacity, cloth_temperature, face, face_active, conductance, dt,
    *, barycentric=None,
) -> ClothHeat:
    """Exchange once per triangle in input order, then gather temperature increments.

    Particle and cloth scalars are (env, particle) and (env, vertex); positions
    append xyz. Shared face and optional barycentric coordinates are (face, 3),
    with one sample per current face (default centroid). Activity and conductance
    per unit area broadcast to (env, face); dt is scalar or per environment.
    Grid heat and temperature are pre-exchange, samples read the latest state.
    Positive sample heat enters cloth. Limit both the interpolated temperature
    correction and each nodal temperature change to the initial sample gap.
    Inactive or unsupported faces exchange zero. A grid node whose capacity is at
    or below the smallest normal number of the dtype is empty
    (``mpm_grid_update.static.held``: its reciprocal is inf on the device).
    """
    dtype = position.dtype
    fields = mass, specific_heat, temperature, cloth_position, cloth_capacity, cloth_temperature
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise TypeError('expected shared float32 or float64 precision')
    if (mass.ndim != 2 or position.shape != (*mass.shape, 3) or valid.dtype != np.bool_
            or not mass.shape == specific_heat.shape == temperature.shape == valid.shape):
        raise ValueError('inconsistent particle fields')
    if (cloth_capacity.ndim != 2 or len(cloth_capacity) != len(mass) or cloth_temperature.shape != cloth_capacity.shape
            or cloth_position.shape != (*cloth_capacity.shape, 3)):
        raise ValueError('inconsistent cloth fields')
    face = np.asarray(face)
    if (face.ndim != 2 or face.shape[1] != 3 or face.dtype.kind not in 'iu'
            or np.any(face < 0) or np.any(face >= cloth_capacity.shape[1])):
        raise ValueError('expected triangle vertex indices')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 0):
        raise ValueError('expected three nonnegative grid sizes')
    count = prod(map(int, shape))
    if count > np.iinfo(np.int32).max:
        raise ValueError('grid exceeds int32 indexing')
    origin = np.asarray(origin, dtype=dtype)
    spacing = np.asarray(spacing, dtype=dtype)
    if (origin.shape != (3,) or not np.isfinite(origin).all() or spacing.shape not in ((), (3,))
            or not np.isfinite(spacing).all() or np.any(spacing <= 0)):
        raise ValueError('expected finite xyz origin and positive scalar or xyz spacing')
    grid = origin, spacing, shape.astype(np.intp)
    samples = len(mass), len(face)
    active = np.broadcast_to(face_active, samples)
    rate = np.broadcast_to(np.asarray(conductance, dtype=dtype), samples)
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(mass),))
    if active.dtype != np.bool_ or any(not np.isfinite(value).all() or np.any(value < 0) for value in (rate, step)):
        raise ValueError('expected boolean activity and finite nonnegative conductance and dt')
    bary = np.broadcast_to(np.asarray(1 / 3 if barycentric is None else barycentric, dtype=dtype), face.shape)
    if not np.isfinite(bary).all() or np.any(bary < 0) or np.any(abs(bary.sum(axis=1) - 1) > 16 * np.finfo(dtype).eps):
        raise ValueError('expected nonnegative unit-sum barycentric coordinates')

    live = valid & (mass > 0) & (specific_heat > 0)
    index, _, weight, _ = _stencil(position, live, *grid)
    env, particle, slot = np.nonzero(weight > 0)
    target = env, index[env, particle, slot]
    fraction = _normalized(weight)[env, particle, slot]
    amount = fraction * (mass[env, particle] * specific_heat[env, particle])
    capacity = np.zeros((len(mass), count), dtype=dtype)
    heat = np.zeros_like(capacity)
    np.add.at(capacity, target, amount)
    np.add.at(heat, target, amount * temperature[env, particle])
    occupied = held(capacity)
    initial = _per_capacity(heat, capacity, occupied)
    change = np.zeros_like(heat)
    node_heat = np.zeros_like(cloth_capacity)

    vertices = cloth_position[:, face]
    offsets = ((vertices - origin) * bary[..., None]).sum(axis=2)
    points = origin + offsets
    first, second, third = np.moveaxis(vertices, 2, 0)
    area = 0.5 * norm(np.cross(second - first, third - first))
    enabled = active & (area > 0) & np.all((cloth_capacity[:, face] > 0) | (bary == 0), axis=2)
    area = np.where(enabled, area, 0)
    indices, _, weights, _ = _stencil(offsets, enabled, np.zeros_like(origin), spacing, grid[2])
    grid_sample = np.zeros(samples, dtype=dtype)
    cloth_sample = np.zeros_like(grid_sample)
    exchange = np.zeros_like(grid_sample)
    rows = np.arange(len(mass))[:, None]
    for sample, nodes in enumerate(face):
        if not count:
            break
        corners = rows, nodes
        cells = rows, np.maximum(indices[:, sample], 0)
        local, held_local = capacity[cells], occupied[cells]
        basis = _normalized(np.where(held_local, weights[:, sample], 0))
        supported = np.any(basis > 0, axis=1)
        grid_temp = initial[cells] + _per_capacity(change[cells], local, held_local)
        cloth_temp = cloth_temperature[corners] + _per_capacity(node_heat[corners], cloth_capacity[corners])
        coeff = bary[sample]
        grid_sample[:, sample] = (basis * grid_temp).sum(axis=1)
        cloth_sample[:, sample] = np.where(supported, (coeff * cloth_temp).sum(axis=1), 0)
        grid_response = _per_capacity(basis, local, held_local)
        cloth_response = _per_capacity(coeff, cloth_capacity[corners])
        inverse = (basis * grid_response).sum(axis=1) + (coeff * cloth_response).sum(axis=1)
        inverse = np.maximum(inverse, np.maximum(grid_response.max(axis=1), cloth_response.max(axis=1)))
        limit = np.divide(1, inverse, out=np.zeros_like(inverse), where=supported)
        difference = grid_sample[:, sample] - cloth_sample[:, sample]
        flow = difference * np.minimum(rate[:, sample] * step * area[:, sample], limit)
        exchange[:, sample] = flow
        np.add.at(change, cells, -basis * flow[:, None])
        np.add.at(node_heat, corners, coeff * flow[:, None])

    delta = _per_capacity(change, capacity, occupied)
    increment = np.zeros_like(temperature)
    np.add.at(increment, (env, particle), fraction * delta[target])
    updated = np.where(increment != 0, temperature + increment, temperature)
    cloth_delta = _per_capacity(node_heat, cloth_capacity)
    cloth_new = np.where(cloth_delta != 0, cloth_temperature + cloth_delta, cloth_temperature)
    return ClothHeat(capacity, heat, initial, points, area, grid_sample, cloth_sample, exchange,
                     change, node_heat, initial + delta, cloth_new, updated)


EnthalpyExchange = namedtuple('EnthalpyExchange', BINDING.writes)


def run(position, mass, specific_enthalpy, material, valid, particle_fixed,
        cloth_position, cloth_capacity, cloth_temperature, cloth_fixed, face,
        face_active, radius, conductance, dt, *, knot_temperature, specific_heat,
        reference_temperature, reference_enthalpy) -> EnthalpyExchange:
    """One simultaneous explicit step, using heat-capacity curve material tables (no environment axis).

    Particle and node fields are (env, item), positions append xyz. Current
    triangle indices may be shared or (env, face, 3). Radius and conductance
    per area broadcast to (env, face); dt is scalar or per environment.
    Normalize linear radial weights over particles at each centroid. Pair
    fields are (env, particle, face), heat positive into cloth. Fixed heat is
    external, added to raw particle/node heat. Choose a stable dt externally.
    """
    dtype = mass.dtype
    fields = (position, specific_enthalpy, cloth_position, cloth_capacity, cloth_temperature,
              knot_temperature, specific_heat, reference_temperature, reference_enthalpy)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise TypeError('expected common float32 or float64 precision')
    if (mass.ndim != 2 or position.shape != (*mass.shape, 3)
            or not mass.shape == specific_enthalpy.shape == material.shape == valid.shape == particle_fixed.shape):
        raise ValueError('inconsistent particle fields')
    if (cloth_capacity.ndim != 2 or len(cloth_capacity) != len(mass)
            or cloth_position.shape != (*cloth_capacity.shape, 3)
            or not cloth_capacity.shape == cloth_temperature.shape == cloth_fixed.shape):
        raise ValueError('inconsistent cloth fields')
    face = np.asarray(face)
    if face.ndim not in (2, 3) or face.shape[-1] != 3 or face.dtype.kind not in 'iu':
        raise ValueError('expected integer triangle indices')
    samples = len(mass), face.shape[-2]
    face = np.broadcast_to(face, (*samples, 3))
    active = np.broadcast_to(face_active, samples)
    if material.dtype.kind not in 'iu' or any(mask.dtype != np.bool_ for mask in (
            valid, particle_fixed, cloth_fixed, active)):
        raise TypeError('expected integer materials and boolean masks')
    radius, rate = (np.broadcast_to(np.asarray(value, dtype=dtype), samples) for value in (radius, conductance))
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(mass),))
    if (np.any(radius <= 0) or np.any(rate < 0) or np.any(step < 0)
            or not all(np.isfinite(value).all() for value in (radius, rate, step))):
        raise ValueError('expected finite positive radius and nonnegative conductance and dt')

    live = valid & (mass > 0)
    ids = material[live]
    if (reference_temperature.ndim != 1 or reference_temperature.shape != reference_enthalpy.shape
            or np.any(ids < 0) or np.any(ids >= len(reference_temperature))):
        raise ValueError('invalid material references')
    if not np.isfinite(mass[valid]).all() or not np.isfinite(position[live]).all():
        raise ValueError('nonfinite particle state')
    base = np.zeros_like(mass)
    base[live] = reference_temperature[ids]
    curves = knot_temperature, specific_heat, reference_temperature, reference_enthalpy

    def recover(enthalpy):
        delta = np.zeros_like(mass)
        delta[live] = enthalpy[live] - reference_enthalpy[ids]
        return calorimetry(np.ones_like(mass), base, delta, material, live, *curves).particle_temperature

    initial = recover(specific_enthalpy)
    env, sample = np.nonzero(active)
    nodes = face[env, sample]
    if np.any(nodes < 0) or np.any(nodes >= cloth_capacity.shape[1]):
        raise ValueError('active face outside cloth')
    corners = env[:, None], nodes
    vertices = cloth_position[corners]
    temperatures = cloth_temperature[corners]
    if not all(np.isfinite(value).all() for value in (vertices, temperatures, cloth_capacity[corners])):
        raise ValueError('nonfinite cloth state')
    points = np.zeros((*samples, 3), dtype=dtype)
    area = np.zeros(samples, dtype=dtype)
    sample_temperature = np.zeros_like(area)
    points[active] = vertices.mean(axis=1)
    sample_temperature[active] = temperatures.mean(axis=1)
    first, second, third = np.moveaxis(vertices, 1, 0)
    area[active] = .5 * norm(np.cross(second - first, third - first))
    enabled = np.zeros_like(active)
    enabled[active] = (area[active] > 0) & (cloth_capacity[corners] > 0).all(axis=1)
    distance = norm(np.where(live[..., None], position, 0)[:, :, None] - points[:, None])
    raw = np.where(live[..., None] & enabled[:, None], np.maximum(radius[:, None] - distance, 0), 0)
    weight = _normalized(raw, axis=1)
    pair = (step[:, None] * rate * area)[:, None] * weight * (initial[..., None] - sample_temperature[:, None])
    particle_heat = -pair.sum(axis=2)
    node_heat = np.zeros_like(cloth_capacity)
    np.add.at(node_heat, corners, pair.sum(axis=1)[active, None] / 3)
    particle_fixed_heat = np.where(particle_fixed, -particle_heat, 0)
    cloth_fixed_heat = np.where(cloth_fixed, -node_heat, 0)
    updated = specific_enthalpy.copy()
    moving = live & ~particle_fixed & (particle_heat != 0)
    updated[moving] += particle_heat[moving] / mass[moving]
    cloth_new = cloth_temperature.copy()
    changing = ~cloth_fixed & (node_heat != 0)
    cloth_new[changing] += node_heat[changing] / cloth_capacity[changing]
    return EnthalpyExchange(initial, points, area, sample_temperature, weight, pair, particle_heat,
                            node_heat, particle_fixed_heat, cloth_fixed_heat, updated, recover(updated), cloth_new)
