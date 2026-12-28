"""Conservative PIC transfer between aligned 2:1 Cartesian node grids."""

from math import prod
from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.static import held


class GridTransfer(NamedTuple):
    transferred: np.ndarray
    remaining_mass: np.ndarray
    remaining_momentum: np.ndarray
    grid_mass: np.ndarray
    grid_momentum: np.ndarray
    grid_velocity: np.ndarray
    updated: np.ndarray
    particle_velocity_new: np.ndarray


def _shape(shape):
    sizes = np.asarray(shape)
    if sizes.shape != (3,) or sizes.dtype.kind not in 'iu' or np.any(sizes < 0):
        raise ValueError('expected three nonnegative node counts')
    return tuple(map(int, sizes))


def _union(mask, nenv, count):
    if mask.dtype != np.bool_ or mask.ndim not in (2, 3) or mask.shape[0] != nenv or mask.shape[-1] != count:
        raise ValueError('expected boolean (env, [region,] node) mask')
    return mask if mask.ndim == 2 else mask.any(axis=1)


def _overlaps(coarse, fine, dtype):
    """List each intersecting pair once, in units of one fine node volume."""
    coord = np.indices(fine).reshape(3, -1).T
    corners = np.indices((2, 2, 2)).reshape(3, 8).T
    neighbor = coord[:, None, :] // 2 + corners
    distance = np.abs(2 * neighbor - coord[:, None, :])
    child, slot = np.nonzero(((neighbor < coarse) & (distance <= 1)).all(axis=-1))
    parent = np.ravel_multi_index(neighbor[child, slot].T, coarse)
    volume = (1 - distance[child, slot].astype(dtype) / 2).prod(axis=-1)
    return parent, child, volume


def _sample(position, valid, origin, spacing, shape, mass, velocity):
    if not mass.shape[1]:
        return np.zeros_like(valid), np.zeros_like(position)
    dtype = position.dtype
    last = np.asarray(shape) - 1
    upper = origin + last.astype(dtype) * spacing
    inside = valid & ((position >= origin) & (position <= upper)).all(axis=-1)
    point = np.where(inside[..., None], position, origin)
    coord = np.where(point == upper, last.astype(dtype), (point - origin) / spacing)
    base = np.minimum(np.floor(coord).astype(np.intp), last)
    fraction = (coord - base.astype(dtype))[..., None, :]
    corners = np.indices((2, 2, 2)).reshape(3, 8).T
    nodes = base[..., None, :] + corners
    index = np.ravel_multi_index(np.moveaxis(nodes, -1, 0), shape, mode='clip')
    occupied = held(mass[np.arange(len(mass))[:, None, None], index])
    support = inside[..., None] & occupied & (nodes <= last).all(axis=-1)
    weight = np.where(corners, fraction, 1 - fraction).prod(axis=-1)
    weight = np.where(support, weight, 0)
    total = weight.sum(axis=-1, keepdims=True)
    np.divide(weight, total, out=weight, where=total > 0)
    updated = total[..., 0] > 0
    return updated, mpm_grid_to_particle(velocity, index, weight, updated, support)


def run(mass, momentum, source_valid, target_valid, source_shape, target_shape,
        position, particle_valid, origin, fine_spacing, *, to_fine: bool) -> GridTransfer:
    """Move selected positive source nodes to a fresh target and sample it.

    Both levels start at origin. Coarse spacing is twice scalar or xyz
    fine_spacing. Shapes count nodes; extents can differ. Grid arrays are
    (env, node[, 3]), z fastest. Boolean region masks may have an extra
    axis between env and node; overlapping regions form a set union.

    Normalize node-centered box intersections per source after truncation.
    Unselected or unsupported sources remain on the old level. Particles
    (env, particle, 3) sample positive-mass target nodes by normalized
    trilinear hats in the closed domain. No support gives False and zero.
    """
    source, target = _shape(source_shape), _shape(target_shape)
    dtype = mass.dtype
    if dtype not in (np.float32, np.float64) or momentum.dtype != dtype or position.dtype != dtype:
        raise TypeError('grid and particle fields must share float32 or float64 precision')
    if mass.ndim != 2 or mass.shape[1] != prod(source) or momentum.shape != (*mass.shape, 3):
        raise ValueError('inconsistent source fields')
    if (particle_valid.ndim != 2 or particle_valid.dtype != np.bool_ or len(particle_valid) != len(mass)
            or position.shape != (*particle_valid.shape, 3)):
        raise ValueError('inconsistent particle fields')
    if not isinstance(to_fine, (bool, np.bool_)):
        raise TypeError('to_fine must be boolean')
    origin = np.asarray(origin, dtype=dtype)
    spacing = np.asarray(fine_spacing, dtype=dtype)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('expected finite xyz origin')
    if spacing.shape not in ((), (3,)) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('expected positive finite scalar or xyz fine spacing')

    selected = _union(source_valid, len(mass), prod(source)) & (mass > 0)
    allowed = _union(target_valid, len(mass), prod(target))
    if to_fine:
        src, dst, overlap = _overlaps(source, target, dtype)
    else:
        dst, src, overlap = _overlaps(target, source, dtype)
    env, edge = np.nonzero(selected[:, src] & allowed[:, dst])
    donor = env, src[edge]
    receiver = env, dst[edge]
    total = np.zeros_like(mass)
    np.add.at(total, donor, overlap[edge])
    weight = overlap[edge] / total[donor]
    grid_mass = np.zeros(allowed.shape, dtype=dtype)
    grid_momentum = np.zeros((*allowed.shape, 3), dtype=dtype)
    np.add.at(grid_mass, receiver, weight * mass[donor])
    np.add.at(grid_momentum, receiver, weight[:, None] * momentum[donor])
    velocity = np.zeros_like(grid_momentum)
    np.divide(grid_momentum, grid_mass[..., None], out=velocity, where=held(grid_mass)[..., None])
    updated, sampled = _sample(position, particle_valid, origin, spacing if to_fine else 2 * spacing,
                               target, grid_mass, velocity)
    moved = total > 0
    return GridTransfer(moved, np.where(moved, 0, mass), np.where(moved[..., None], 0, momentum),
                        grid_mass, grid_momentum, velocity, updated, sampled)
