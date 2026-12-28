"""One explicit, conservative thermal step on a finite Cartesian MPM grid."""

from math import prod
from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held


class HeatTransfer(NamedTuple):
    grid_capacity: np.ndarray
    grid_heat: np.ndarray
    grid_temperature: np.ndarray
    conduction_heat: np.ndarray
    boundary_heat: np.ndarray
    grid_heat_new: np.ndarray
    grid_temperature_new: np.ndarray
    particle_temperature: np.ndarray


def _conduct(temperature, occupied, shape, conductance, dt):
    nodes = np.arange(prod(shape)).reshape(shape)
    heat = np.zeros_like(temperature)
    for axis, coefficient in enumerate(conductance):
        lines = np.moveaxis(nodes, axis, 0)
        left, right = lines[:-1].ravel(), lines[1:].ravel()
        connected = occupied[:, left] & occupied[:, right]
        flow = dt * coefficient * (temperature[:, right] - temperature[:, left])
        exchange = np.where(connected, flow, 0)
        heat[:, left] += exchange
        heat[:, right] -= exchange
    return heat


def run(mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid,
        grid_shape, conductance, dt, *, boundary_power=0, fixed=None, fixed_temperature=None) -> HeatTransfer:
    """Scatter capacity and heat, exchange once per face, gather temperature increments.

    Particle arrays are (env, particle); slots append a neighbor axis. Positive
    surviving weights are normalized per particle. Grid fields are (env, node),
    z fastest. Conductance is scalar or xyz per edge, dt scalar or per env.
    The caller chooses a stable explicit step. Boundary power is positive inward.
    Occupied fixed nodes use the prescribed temperature during and after exchange;
    boundary_heat includes their net thermostat input, not internal conduction.
    Empty nodes ignore boundaries; a node whose capacity is at or below the
    smallest normal number of the dtype is empty (``mpm_grid_update.static.held``:
    its reciprocal is inf on the device). Each call rebuilds the grid from current slots.
    A particle whose temperature, mass or specific heat is not finite takes no part:
    it scatters nothing, gets no increment and keeps its own temperature, so the
    other particles of its environment step as if it were not valid.
    """
    dtype = mass.dtype
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (specific_heat, temperature, weight)
    ):
        raise TypeError('particle fields and weights must share float32 or float64 precision')
    if mass.ndim != 2 or any(field.shape != mass.shape for field in (specific_heat, temperature, valid)):
        raise ValueError('expected particle fields on (env, particle)')
    if (weight.ndim != 3 or weight.shape[:2] != mass.shape
            or not (weight.shape == node_index.shape == neighbor_valid.shape)):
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
    for field in (dt, conductance):
        if not np.isfinite(field).all() or np.any(field < 0):
            raise ValueError('expected finite nonnegative dt and conductance')

    active = (valid & (mass > 0) & (specific_heat > 0) & np.isfinite(temperature) & np.isfinite(mass)
              & np.isfinite(specific_heat))
    surviving = np.where(active[..., None] & neighbor_valid & (weight > 0), weight, 0)
    env, particle, slot = np.nonzero(surviving)
    index = node_index[env, particle, slot]
    if np.any(index < 0) or np.any(index >= grid[1]):
        raise IndexError('active slot outside grid')
    fraction = surviving[env, particle, slot] / surviving.sum(axis=-1)[env, particle]
    amount = fraction * (mass[env, particle] * specific_heat[env, particle])
    capacity = np.zeros(grid, dtype=dtype)
    heat = np.zeros_like(capacity)
    np.add.at(capacity, (env, index), amount)
    np.add.at(heat, (env, index), amount * temperature[env, particle])
    occupied = held(capacity)
    initial = np.divide(heat, capacity, out=np.zeros_like(heat), where=occupied)

    if (fixed is None) != (fixed_temperature is None):
        raise ValueError('supply fixed mask and temperature together')
    if fixed is None:
        fixed = np.zeros(grid, dtype=bool)
        source = initial
    else:
        if fixed.shape != grid or fixed.dtype != np.bool_:
            raise ValueError('expected boolean fixed mask on (env, node)')
        fixed = fixed & occupied
        target = np.broadcast_to(np.asarray(fixed_temperature, dtype=dtype), grid)
        source = np.where(fixed, target, initial)
    internal = _conduct(source, occupied, shape, conductance, dt)
    power = np.broadcast_to(np.asarray(boundary_power, dtype=dtype), grid)
    external = np.where(occupied, dt * power, 0)
    external[fixed] = (capacity * source - heat - internal)[fixed]
    change = internal + external
    delta = np.divide(change, capacity, out=np.zeros_like(heat), where=occupied)
    delta[fixed] = (source - initial)[fixed]
    final = np.where(fixed, source, initial + delta)
    heat_new = np.where(fixed, capacity * source, heat + change)
    increment = np.zeros_like(temperature)
    np.add.at(increment, (env, particle), fraction * delta[env, index])
    updated = temperature.copy()
    updated[increment != 0] += increment[increment != 0]
    return HeatTransfer(capacity, heat, initial, internal, external, heat_new, final, updated)
