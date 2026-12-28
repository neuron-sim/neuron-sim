"""Conservative thermal contact between MPM grid nodes and FEM material points."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held


class MpmFemHeatExchange(NamedTuple):
    grid_capacity: np.ndarray
    grid_heat: np.ndarray
    grid_temperature: np.ndarray
    surface_position: np.ndarray
    surface_temperature: np.ndarray
    coverage: np.ndarray
    exchange_heat: np.ndarray
    grid_change: np.ndarray
    grid_heat_new: np.ndarray
    grid_temperature_new: np.ndarray
    fem_heat: np.ndarray
    fixed_heat: np.ndarray
    fem_temperature: np.ndarray
    particle_temperature: np.ndarray


def _ratio(numerator, denominator, where=None):
    where = denominator > 0 if where is None else where
    return np.divide(numerator, denominator, out=np.zeros_like(denominator), where=where)


def mpm_fem_heat_exchange(mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid,
                          grid_position, faces, face_index, barycentric, fem_position, fem_capacity,
                          fem_temperature, spacing, conductance, dt, *, fixed=False) -> MpmFemHeatExchange:
    """Advance just the interface, rebuilding the grid from the current particle slots.

    Particle fields (env, particle) append a slot axis for indices, weights and masks.
    Grid and FEM positions are (env, node, 3). Each (env, sample) face_index selects
    a triangle in faces or -1 for padding. Its barycentric triple follows face order.
    Conductance includes sample area and broadcasts to (env, sample). The tensor
    tent of width spacing (scalar or xyz radius) gives (env, sample, grid) coverage.
    dt is scalar or per environment. Positive exchange heats the grid.

    A free vertex without capacity disables samples using it. Fixed vertices hold
    their input temperatures; fixed_heat is external heat supplied to the system.
    The explicit conductance cap uses the row sum of the active contact response
    matrix, including other contacts sharing a grid node or free FEM vertices.
    A grid node whose capacity is at or below the smallest normal number of the
    dtype is empty (``mpm_grid_update.static.held``: its reciprocal is inf on the
    device): no coverage, no exchange.
    """
    dtype = temperature.dtype
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in (
        mass, specific_heat, weight, grid_position, barycentric, fem_position, fem_capacity, fem_temperature
    )):
        raise TypeError('state and interpolation fields must share float32 or float64 precision')
    batch = len(temperature)
    grid = grid_position.shape[:2]
    if (temperature.ndim != 2 or not (mass.shape == specific_heat.shape == valid.shape == temperature.shape)
            or weight.ndim != 3 or weight.shape[:2] != temperature.shape
            or not (weight.shape == node_index.shape == neighbor_valid.shape)):
        raise ValueError('inconsistent particle or neighbor fields')
    if (grid_position.ndim != 3 or grid_position.shape != (batch, grid[1], 3) or fem_temperature.ndim != 2
            or fem_temperature.shape[0] != batch or fem_capacity.shape != fem_temperature.shape
            or fem_position.shape != (*fem_temperature.shape, 3) or faces.shape[1:] != (3,)
            or face_index.ndim != 2 or face_index.shape[0] != batch or barycentric.shape != (*face_index.shape, 3)):
        raise ValueError('inconsistent grid, FEM or binding fields')
    if any(field.dtype.kind not in 'iu' for field in (node_index, faces, face_index)) or any(
        np.asarray(field).dtype != np.bool_ for field in (valid, neighbor_valid, fixed)
    ):
        raise TypeError('expected integer indices and boolean masks')
    fixed = np.broadcast_to(fixed, fem_temperature.shape)
    spacing = np.broadcast_to(np.asarray(spacing, dtype=dtype), (3,))
    conductance = np.broadcast_to(np.asarray(conductance, dtype=dtype), face_index.shape)
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (batch,))
    if np.any(spacing <= 0) or any(not np.isfinite(field).all() or np.any(field < 0)
                                  for field in (spacing, conductance, dt)):
        raise ValueError('expected positive spacing and nonnegative conductance and dt')

    live = valid & (mass > 0) & (specific_heat > 0)
    slots = np.where(live[..., None] & neighbor_valid & (weight > 0), weight, 0)
    env, particle, slot = np.nonzero(slots)
    node = node_index[env, particle, slot]
    if np.any(node < 0) or np.any(node >= grid[1]):
        raise IndexError('particle slot outside grid')
    fraction = slots[env, particle, slot] / slots.sum(axis=-1)[env, particle]
    portion = fraction * (mass[env, particle] * specific_heat[env, particle])
    capacity = np.zeros(grid, dtype=dtype)
    heat = np.zeros_like(capacity)
    np.add.at(capacity, (env, node), portion)
    np.add.at(heat, (env, node), portion * temperature[env, particle])
    occupied = held(capacity)
    initial = _ratio(heat, capacity, occupied)

    if np.any(face_index < -1) or np.any(face_index >= len(faces)):
        raise IndexError('invalid face binding')
    row, sample = np.nonzero(face_index >= 0)
    vertices = faces[face_index[row, sample]]
    if np.any(vertices < 0) or np.any(vertices >= fem_temperature.shape[1]):
        raise IndexError('face outside FEM mesh')
    binding = (row[:, None], vertices)
    basis = barycentric[row, sample]
    if np.any(basis < 0) or not np.all(abs(basis.sum(axis=1) - 1) <= 16 * np.finfo(dtype).eps):
        raise ValueError('expected nonnegative unit-sum barycentric weights')
    triangle = fem_position[binding]
    area_vector = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    usable = np.any(area_vector != 0, axis=1) & np.all(
        (basis == 0) | fixed[binding] | (fem_capacity[binding] > 0), axis=1
    )
    position = np.zeros_like(barycentric)
    surface = np.zeros(face_index.shape, dtype=dtype)
    position[row, sample] = (basis[..., None] * triangle).sum(axis=1)
    surface[row, sample] = (basis * fem_temperature[binding]).sum(axis=1)
    offset = grid_position[row] - position[row, sample, None]
    tent = np.maximum(1 - abs(offset) / spacing, 0).prod(axis=-1)
    coverage = np.zeros((*face_index.shape, grid[1]), dtype=dtype)
    coverage[row, sample] = np.where(usable[:, None] & occupied[row], tent, 0)

    coefficient = dt[:, None, None] * conductance[..., None] * coverage
    active = coefficient > 0
    grid_load = _ratio(active.sum(axis=1, dtype=dtype), capacity, occupied)
    load = np.zeros_like(fem_capacity)
    np.add.at(load, binding, basis * active.sum(axis=2, dtype=dtype)[row, sample, None])
    response = np.where(fixed, 0, _ratio(load, fem_capacity))
    point_load = np.zeros_like(surface)
    point_load[row, sample] = (basis * response[binding]).sum(axis=1)
    limit = _ratio(1, grid_load[:, None, :] + point_load[..., None])
    exchange = np.minimum(coefficient, limit) * (surface[..., None] - initial[:, None, :])
    change = exchange.sum(axis=1)
    fem_heat = np.zeros_like(fem_capacity)
    np.add.at(fem_heat, binding, -basis * exchange.sum(axis=2)[row, sample, None])
    external = np.where(fixed, -fem_heat, 0)
    updated = fem_temperature.copy()
    free = ~fixed & (fem_capacity > 0)
    moving = free & (fem_heat != 0)
    updated[moving] += fem_heat[moving] / fem_capacity[moving]
    delta = _ratio(change, capacity, occupied)
    increment = np.zeros_like(temperature)
    np.add.at(increment, (env, particle), fraction * delta[env, node])
    particles = temperature.copy()
    particles[increment != 0] += increment[increment != 0]
    return MpmFemHeatExchange(capacity, heat, initial, position, surface, coverage, exchange,
                              change, heat + change, initial + delta, fem_heat, external, updated, particles)
