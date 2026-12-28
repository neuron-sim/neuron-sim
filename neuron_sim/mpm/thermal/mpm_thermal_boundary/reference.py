"""Explicit MPM heat exchange on the six exterior faces of a finite grid."""

from math import prod
from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held

from neuron_sim.mpm.thermal.mpm_heat_transfer.reference import _conduct


class ThermalBoundary(NamedTuple):
    grid_capacity: np.ndarray
    grid_heat: np.ndarray
    grid_temperature: np.ndarray
    conduction_heat: np.ndarray
    flux_heat: np.ndarray
    convection_heat: np.ndarray
    fixed_heat: np.ndarray
    boundary_heat: np.ndarray
    external_heat: np.ndarray
    grid_heat_new: np.ndarray
    grid_temperature_new: np.ndarray
    slot_heat: np.ndarray
    particle_heat: np.ndarray
    particle_energy: np.ndarray


def _faces(shape, occupied, temperature, dt, enabled, area, flux, convection, ambient, fixed, fixed_temperature):
    size = (*occupied.shape, 6)

    def mask(value):
        if np.asarray(value).dtype != np.bool_:
            raise TypeError('face masks must be boolean')
        return np.broadcast_to(value, size)

    def field(value, active):
        data = np.where(active, np.broadcast_to(np.asarray(value, temperature.dtype), size), 0)
        if not np.isfinite(data).all():
            raise ValueError('nonfinite active face data')
        return data

    coords = np.indices(shape).reshape(3, -1).T
    exterior = np.stack((coords == 0, coords == np.asarray(shape) - 1), axis=-1).reshape(-1, 6)
    active = occupied[..., None] & exterior & mask(enabled)
    prescribed = active & mask(fixed)
    pinned = prescribed.any(axis=-1)
    if fixed_temperature is None and pinned.any():
        raise ValueError('missing fixed temperature')
    targets = field(0 if fixed_temperature is None else fixed_temperature, prescribed)
    target = np.where(prescribed, targets, -np.inf).max(axis=-1)
    if np.any(prescribed & (targets != target[..., None])):
        raise ValueError('conflicting fixed temperatures at one node')
    source = np.where(pinned, target, temperature)
    area = field(area, active)
    exposed = area > 0
    coefficient = field(convection, exposed)
    if np.any(area < 0) or np.any(coefficient < 0):
        raise ValueError('expected nonnegative area and convection coefficient')
    power = area * field(flux, exposed)
    cooling = area * coefficient * (field(ambient, coefficient > 0) - source[..., None])
    return pinned, source, dt * power.sum(axis=-1), dt * cooling.sum(axis=-1)


def run(mass, specific_heat, energy, valid, node_index, weight, neighbor_valid, grid_shape, conductance, dt,
        *, enabled=True, area=1, flux=0, convection=0, ambient=0, fixed=False,
        fixed_temperature=None) -> ThermalBoundary:
    """Advance total particle internal energy U = mass * specific_heat * temperature.

    Particle arrays are (env, particle); neighbors append a slot axis. Nodes are
    z-fastest. Face parameters broadcast to (env, node, 6), ordered -x,+x,-y,+y,-z,+z.
    Each incident enabled face contributes its nodal area times inward flux and
    h*(ambient-T). Coincident fixed faces must agree. Their common temperature
    applies during conduction and convection and at step end, even for dt=0.
    fixed_heat is the additional thermostat heat; external_heat sums boundary_heat
    per environment. The caller chooses a stable explicit step. A particle whose
    energy is not finite takes no part: it keeps its energy and scatters and
    receives nothing, so the other particles step as if it were not valid.
    A node whose capacity is at or below the smallest normal number of the dtype
    is empty (``mpm_grid_update.static.held``: its reciprocal is inf on the
    device): no exchange, no faces.
    """
    dtype = mass.dtype
    if dtype not in (np.float32, np.float64) or any(arr.dtype != dtype for arr in (specific_heat, energy, weight)):
        raise TypeError('expected matching float32 or float64 fields')
    if mass.ndim != 2 or not (mass.shape == specific_heat.shape == energy.shape == valid.shape):
        raise ValueError('expected matching (env, particle) arrays')
    if (weight.ndim != 3 or weight.shape[:2] != mass.shape
            or not (node_index.shape == weight.shape == neighbor_valid.shape)):
        raise ValueError('expected matching (env, particle, slot) arrays')
    if node_index.dtype.kind not in 'iu' or valid.dtype != np.bool_ or neighbor_valid.dtype != np.bool_:
        raise TypeError('expected integer indices and boolean masks')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 0):
        raise ValueError('expected three nonnegative node counts')
    shape = tuple(map(int, shape))
    dt = np.broadcast_to(np.asarray(dt, dtype), (len(mass),))[:, None]
    conductance = np.broadcast_to(np.asarray(conductance, dtype), (3,))
    for value in (dt, conductance):
        if not np.isfinite(value).all() or np.any(value < 0):
            raise ValueError('expected finite nonnegative dt and conductance')

    active = valid & (mass > 0) & (specific_heat > 0) & np.isfinite(energy)
    surviving = np.where(active[..., None] & neighbor_valid & (weight > 0), weight, 0)
    slots = np.nonzero(surviving)
    env, particle, _ = slots
    index = node_index[slots]
    if np.any(index < 0) or np.any(index >= prod(shape)):
        raise IndexError('active slot outside grid')
    if not np.isfinite(surviving[slots]).all() or any(
            not np.isfinite(field[env, particle]).all() for field in (mass, specific_heat, energy)):
        raise ValueError('nonfinite participating particle data')
    nodes = (env, index)
    fraction = surviving[slots] / surviving.sum(axis=-1)[env, particle]
    amount = fraction * (mass[env, particle] * specific_heat[env, particle])
    capacity = np.zeros((len(mass), prod(shape)), dtype)
    heat = np.zeros_like(capacity)
    np.add.at(capacity, nodes, amount)
    np.add.at(heat, nodes, fraction * energy[env, particle])
    occupied = held(capacity)
    initial = np.divide(heat, capacity, out=np.zeros_like(heat), where=occupied)
    pinned, source, supplied, convected = _faces(
        shape, occupied, initial, dt, enabled, area, flux, convection, ambient, fixed, fixed_temperature)
    internal = _conduct(source, occupied, shape, conductance, dt)
    required = capacity * source - heat
    external = np.where(pinned, required - internal, supplied + convected)
    reaction = np.where(pinned, external - supplied - convected, 0)
    change = np.where(pinned, required, internal + external)
    updated = np.where(pinned, capacity * source, heat + change)
    final = np.divide(updated, capacity, out=np.zeros_like(heat), where=occupied)
    final[pinned] = source[pinned]
    slot_heat = np.zeros_like(weight)
    portion = np.divide(amount, capacity[nodes], out=np.zeros_like(amount), where=occupied[nodes])
    slot_heat[slots] = portion * change[nodes]
    received = slot_heat.sum(axis=-1)
    result = energy.copy()
    np.add(energy, received, out=result, where=received != 0)
    return ThermalBoundary(capacity, heat, initial, internal, supplied, convected, reaction, external,
                           external.sum(axis=1), updated, final, slot_heat, received, result)
