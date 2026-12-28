"""Fixed-size moving window on a stationary quadratic APIC lattice."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held


class RecenteredGrid(NamedTuple):
    occupied: np.ndarray
    node_min: np.ndarray
    node_max: np.ndarray
    origin_min: np.ndarray
    origin_max: np.ndarray
    origin_cell: np.ndarray
    shift: np.ndarray
    origin: np.ndarray
    node_index: np.ndarray
    neighbor_valid: np.ndarray
    weight: np.ndarray
    grid_mass: np.ndarray
    grid_momentum: np.ndarray
    grid_velocity: np.ndarray
    particle_position: np.ndarray
    history: dict[str, np.ndarray]
    affine: np.ndarray
    particle_velocity_new: np.ndarray
    affine_new: np.ndarray


def _window(center, active, shape, previous):
    occupied = active.any(axis=1)
    limits = np.iinfo(np.int64)
    low = np.min(center, axis=1, where=active[..., None], initial=limits.max) - 1
    high = np.max(center, axis=1, where=active[..., None], initial=limits.min) + 1
    low = np.where(occupied[:, None], low, 0)
    high = np.where(occupied[:, None], high, -1)
    lower = np.where(occupied[:, None], high - (shape - 1), previous)
    upper = np.where(occupied[:, None], low, previous)
    if np.any(lower > upper):
        env, axis = np.argwhere(lower > upper)[0]
        need = int(high[env, axis]) - int(low[env, axis]) + 1
        raise ValueError(f'insufficient grid capacity: environment {env}, axis {axis} needs {need} nodes')
    current = np.clip(previous, lower, upper)
    return occupied, low, high, lower, upper, current


def run(position, mass, velocity, affine, valid, origin, spacing, grid_shape, history, origin_cell=None):
    """Rebuild and transfer without advection, forces or material evolution.

    origin is the fixed physical xyz anchor. Pass the last result's integer
    origin_cell (env, 3) on subsequent calls, keeping the anchor unchanged.
    Bounds are inclusive world lattice indices, including zero-weight end
    slots. Choose the nearest feasible origin on each axis. Empty environments
    have node bounds [0, -1] and pin both origin bounds to the old cell.

    Particle arrays start with (env, particle); history maps names to arbitrary
    particle fields. affine is the physical velocity Jacobian. Its unchanged
    copy describes the relocated particles; affine_new and particle_velocity_new
    are the APIC gather, preserving inactive inputs. Local nodes use z fastest.
    A node of mass at or below the smallest normal number of the dtype is empty
    (``mpm_grid_update.static.held``: its reciprocal is inf on the device):
    velocity 0.
    """
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in (mass, velocity, affine)):
        raise TypeError('particle fields must share float32 or float64 precision')
    if mass.ndim != 2 or valid.shape != mass.shape or valid.dtype != np.bool_:
        raise ValueError('expected mass and boolean valid on (env, particle)')
    if position.shape != (*mass.shape, 3) or velocity.shape != position.shape or affine.shape != (*position.shape, 3):
        raise ValueError('inconsistent particle vector or matrix shape')
    if any(field.shape[:2] != mass.shape for field in history.values()):
        raise ValueError('history must start with (env, particle)')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 0):
        raise ValueError('expected three nonnegative node counts')
    count = int(shape[0]) * int(shape[1]) * int(shape[2])
    if count > np.iinfo(np.int32).max or np.any(shape > np.iinfo(np.int32).max):
        raise ValueError('grid exceeds int32 indexing')
    shape = shape.astype(np.int64)
    anchor = np.asarray(origin, dtype=dtype)
    spacing = np.asarray(spacing, dtype=dtype)
    if anchor.shape != (3,) or not np.isfinite(anchor).all():
        raise ValueError('expected finite xyz origin')
    if spacing.shape not in ((), (3,)) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('expected positive finite scalar or xyz spacing')
    previous = np.zeros((len(mass), 3), dtype=np.int64) if origin_cell is None else np.asarray(origin_cell)
    if previous.shape != (len(mass), 3) or previous.dtype.kind not in 'iu' or not np.can_cast(previous.dtype, np.int64):
        raise ValueError('expected integer origin_cell on (env, 3)')
    previous = previous.astype(np.int64)
    active = valid & (mass > 0)
    coord = (np.where(active[..., None], position, anchor) - anchor) / spacing
    if not np.isfinite(coord).all() or np.any(np.abs(coord) >= 2**62):
        raise ValueError('active positions outside supported lattice range')
    cell = np.floor(coord)
    center = cell.astype(np.int64) + (coord - cell >= 0.5)
    window = _window(center, active, shape, previous)
    current = window[-1]
    shift = current - previous
    if np.any((current > previous) != (shift > 0)) or np.any((current < previous) != (shift < 0)):
        raise ValueError('origin shift exceeds int64 range')

    offsets = np.indices((3, 3, 3)).reshape(3, 27).T - 1
    local = np.where(active[..., None], center - current[:, None], 0)
    nodes = local[..., None, :] + offsets
    flat = (nodes[..., 0] * shape[1] + nodes[..., 1]) * shape[2] + nodes[..., 2]
    inside = np.broadcast_to(active[..., None], flat.shape).copy()
    index = np.where(inside, flat, -1).astype(np.int32)
    delta = coord - center.astype(dtype)
    basis = np.stack((0.5 * (0.5 - delta)**2, 0.75 - delta**2, 0.5 * (0.5 + delta)**2), axis=-2)
    weight = np.where(inside, basis[..., offsets + 1, np.arange(3)].prod(axis=-1), 0)

    env, particle, slot = np.nonzero(weight > 0)
    source = env, particle
    target = env, index[env, particle, slot]
    relative = offsets[slot].astype(dtype) - delta[source]
    distance = relative * spacing
    speed = velocity[source] + np.einsum('nij,nj->ni', affine[source], distance)
    fraction = weight[env, particle, slot]
    amount = mass[source] * fraction
    grid_mass = np.zeros((len(mass), count), dtype=dtype)
    momentum = np.zeros((*grid_mass.shape, 3), dtype=dtype)
    np.add.at(grid_mass, target, amount)
    np.add.at(momentum, target, amount[:, None] * speed)
    grid_velocity = np.zeros_like(momentum)
    np.divide(momentum, grid_mass[..., None], out=grid_velocity, where=held(grid_mass)[..., None])

    sampled = fraction[:, None] * grid_velocity[target]
    recovered = np.where(active[..., None], 0, velocity)
    fitted = np.where(active[..., None, None], 0, affine)
    np.add.at(recovered, source, sampled)
    slope = 4 * relative / spacing
    np.add.at(fitted, source, sampled[:, :, None] * slope[:, None, :])
    return RecenteredGrid(*window, shift, anchor + current.astype(dtype) * spacing, index, inside, weight,
                          grid_mass, momentum, grid_velocity, position.copy(),
                          {name: field.copy() for name, field in history.items()}, affine.copy(), recovered, fitted)
