"""Affine scatter and finite-domain PIC in prescribed Cartesian frames."""

from itertools import product
from math import prod
from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held
from neuron_sim.mpm.domain.mpm_moving_domain.static import BINDING as BINDING
from neuron_sim.mpm.domain.mpm_moving_grid.reference import Frame as Frame
from neuron_sim.mpm.domain.mpm_moving_grid.reference import _apply, _frame
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection
from neuron_sim.mpm.domain.mpm_particle_domain.reference import _stencil

_CORNERS = np.indices((2, 2, 2)).reshape(3, 8).T
_FACES = tuple(np.flatnonzero(column == side)[[0, 1, 3, 2]] for column in _CORNERS.T for side in (0, 1))


class Transfer(NamedTuple):
    local_position: np.ndarray
    local_half_axes: np.ndarray
    relative_velocity: np.ndarray
    relative_affine: np.ndarray
    node_index: np.ndarray
    neighbor_valid: np.ndarray
    weight: np.ndarray
    weight_gradient: np.ndarray
    updated: np.ndarray
    grid_mass: np.ndarray
    grid_momentum: np.ndarray
    grid_velocity: np.ndarray
    relative_velocity_new: np.ndarray
    relative_affine_new: np.ndarray
    local_position_new: np.ndarray
    particle_position: np.ndarray
    particle_velocity_new: np.ndarray
    particle_affine_new: np.ndarray


def _clip(faces, normal, bound):
    """Intersect a convex polyhedron with normal @ parameter <= bound."""
    result = []
    rim = []
    for face in faces:
        distance = face @ normal - bound
        polygon = []
        for end, value in enumerate(distance):
            start = end - 1
            previous = distance[start]
            if (previous < 0 < value) or (previous > 0 > value):
                lower, upper = (start, end) if previous < 0 else (end, start)
                ratio = distance[lower] / (distance[lower] - distance[upper])
                point = face[lower] + ratio * (face[upper] - face[lower])
                rim.append(point)
                polygon.append(point)
            if value == 0:
                rim.append(face[end])
            if value <= 0:
                polygon.append(face[end])
        if len(polygon) >= 3:
            result.append(np.array(polygon))
    if result and rim:
        cap = np.unique(rim, axis=0)
        if len(cap) >= 3:
            planar = np.delete(cap, np.abs(normal).argmax(), axis=1)
            first, second = (planar - planar.mean(axis=0)).T
            result.append(cap[np.argsort(np.arctan2(second, first))])
    return result


def _cell(faces, offset, axes, spacing):
    """Fan to tetrahedra and integrate products of linear barycentric forms."""
    middle = np.concatenate(faces).mean(axis=0)
    triangles = np.array([(face[0], face[rank - 1], face[rank])
                          for face in faces for rank in range(2, len(face))])
    volume = np.abs(np.linalg.det(triangles - middle))
    vertices = np.concatenate((np.broadcast_to(middle, (len(volume), 1, 3)), triangles), axis=1)
    point = np.clip(vertices @ axes.T + offset, 0, 1)
    basis = np.where(_CORNERS, point[:, :, None, :], 1 - point[:, :, None, :])
    sums = basis.sum(axis=1)
    pairs = (basis[..., [1, 2, 0]] * basis[..., [2, 0, 1]]).sum(axis=1)
    triple = sums.prod(axis=-1) + (pairs * sums).sum(axis=-1) + 2 * basis.prod(axis=-1).sum(axis=1)
    double = sums[..., [1, 2, 0]] * sums[..., [2, 0, 1]] + pairs
    weight = volume @ triple / 120
    gradient = (volume[:, None, None] * double).sum(axis=0) / 20
    gradient *= (2 * _CORNERS - 1).astype(axes.dtype) / spacing
    return volume.sum(), weight, gradient


def _integrate(center, axes, spacing, shape):
    """Cut the parameter cube by grid planes, retaining even collapsed axes."""
    if np.all(np.count_nonzero(axes, axis=0) <= 1) and np.all(np.count_nonzero(axes, axis=1) <= 1):
        return _stencil(center / spacing, np.abs(axes).sum(axis=1) / spacing, spacing, shape)
    center = center / spacing
    axes = axes / spacing[:, None]
    radius = np.abs(axes).sum(axis=1)
    ranges = []
    for mid, extent, count in zip(center, radius, shape, strict=True):
        first = int(np.floor(mid - extent))
        stop = int(np.ceil(mid + extent))
        if first == stop:
            first -= 1
            stop += 1
        ranges.append(range(max(0, first), min(count - 1, stop)))
    cube = (2 * _CORNERS - 1).astype(center.dtype)
    total = center.dtype.type(0)
    entries = {}
    for cell in product(*ranges):
        faces = [cube[face] for face in _FACES]
        offset = center - np.asarray(cell, dtype=center.dtype)
        for normal, bound in zip(np.vstack((-axes, axes)), np.concatenate((offset, 1 - offset)), strict=True):
            if bound >= np.abs(normal).sum():
                continue
            distances = np.concatenate(faces) @ normal - bound
            if distances.min() >= 0:
                faces = []
                break
            if distances.max() > 0:
                faces = _clip(faces, normal, bound)
                if not faces:
                    break
        if not faces:
            continue
        volume, weight, gradient = _cell(faces, offset, axes, spacing)
        total += volume
        nodes = np.ravel_multi_index((_CORNERS + cell).T, shape)
        for node, contribution in zip(nodes, np.column_stack((weight, gradient)), strict=True):
            entries[node] = entries.get(node, 0) + contribution
    if not total:
        return None
    index = np.array(sorted(entries))
    values = np.array([entries[node] for node in index]) / total
    keep = (values != 0).any(axis=1)
    return index[keep], values[keep, 0], values[keep, 1:]


def _neighbors(local, axes, active, spacing, shape, nneighbor):
    stencils = {}
    for key in zip(*np.nonzero(active), strict=True):
        values = _integrate(local[key], axes[key], spacing, shape)
        if values is not None:
            stencils[key] = values
    required = max((len(values[0]) for values in stencils.values()), default=0)
    size = required if nneighbor is None else nneighbor
    if not isinstance(size, (int, np.integer)) or size < required:
        raise ValueError(f'nneighbor must accommodate at least {required} nodes')
    index = np.full((*active.shape, size), -1, dtype=np.int32)
    weight = np.zeros(index.shape, dtype=local.dtype)
    gradient = np.zeros((*index.shape, 3), dtype=local.dtype)
    for key, values in stencils.items():
        slots = (*key, slice(len(values[0])))
        index[slots], weight[slots], gradient[slots] = values
    return index, weight, gradient


def run(position, half_axes, mass, velocity, affine, valid, frame, frame_out, spacing, grid_shape, dt=0,
        *, nneighbor=None) -> Transfer:
    """Transfer world particles x + H s for uniform s in [-1,1]^3.

    H contains physical half-axis columns, or xyz half-widths for a world
    aligned box. Average hats and spatial derivatives over the surviving
    domain. Slots are z-fastest, padded to nneighbor or the batch maximum.
    Grid velocities are relative to the moving nodes. Zero mass nodes, and
    nodes of mass at or below the smallest normal number of the dtype
    (``mpm_grid_update.static.held``: its reciprocal is inf on the device),
    have zero relative velocity. Advance in local coordinates then use frame_out;
    unsupported particles retain their world state. H is not evolved.
    """
    dtype = position.dtype
    fields = half_axes, mass, velocity, affine
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise TypeError('real particle fields must share float32 or float64 precision')
    if valid.ndim != 2 or valid.dtype != np.bool_ or valid.shape != mass.shape:
        raise ValueError('expected mass and boolean validity on (env, particle)')
    if position.shape != (*valid.shape, 3) or velocity.shape != position.shape or affine.shape != (*position.shape, 3):
        raise ValueError('expected xyz positions and velocities and 3 by 3 gradients')
    active = valid & (mass > 0)
    if half_axes.shape not in (position.shape, affine.shape):
        raise ValueError('expected half widths or half-axis columns')
    if any(not np.isfinite(field[active]).all() for field in (position, *fields)):
        raise ValueError('expected finite active particle fields')
    if half_axes.ndim == 3:
        if np.any(half_axes[active] < 0):
            raise ValueError('negative half width')
        half_axes = np.where(active[..., None], half_axes, 0)[..., None] * np.eye(3, dtype=dtype)
    else:
        half_axes = np.where(active[..., None, None], half_axes, 0)
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 2):
        raise ValueError('each axis needs at least two nodes')
    shape = tuple(map(int, shape))
    if prod(shape) > np.iinfo(np.int32).max:
        raise ValueError('node count exceeds int32 indexing')
    spacing = np.asarray(spacing, dtype=dtype)
    if spacing.shape not in ((), (3,)) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('expected positive scalar or xyz spacing')
    spacing = np.broadcast_to(spacing, (3,))
    origin, rotation, speed, spin = _frame(frame, len(position), dtype)
    inverse = rotation.swapaxes(-1, -2)
    arm = np.where(active[..., None], position, origin) - origin
    local = _apply(inverse, arm)
    axes = inverse @ half_axes
    relative = _apply(inverse, np.where(active[..., None], velocity, speed) - speed - _apply(spin, arm))
    slope = inverse @ (np.where(active[..., None, None], affine, spin) - spin) @ rotation
    index, weight, gradient = _neighbors(local, axes, active, spacing, shape, nneighbor)
    inside = index >= 0
    updated = inside.any(axis=-1)
    slots = np.nonzero(inside)
    particles = slots[:2]
    nodes = slots[0], index[slots]
    delta = np.stack(np.unravel_index(nodes[1], shape), axis=-1).astype(dtype) * spacing - local[particles]
    nodal = relative[particles] + _apply(slope[particles], delta)
    amount = mass[particles] * weight[slots]
    grid_mass = np.zeros((len(position), prod(shape)), dtype=dtype)
    momentum = np.zeros((*grid_mass.shape, 3), dtype=dtype)
    np.add.at(grid_mass, nodes, amount)
    np.add.at(momentum, nodes, amount[:, None] * nodal)
    grid = np.divide(momentum, grid_mass[..., None], out=np.zeros_like(momentum), where=held(grid_mass)[..., None])
    sampled = np.zeros_like(position)
    jacobian = np.zeros_like(affine)
    np.add.at(sampled, particles, grid[nodes] * weight[slots][:, None])
    np.add.at(jacobian, particles, grid[nodes][:, :, None] * gradient[slots][:, None, :])
    advanced = mpm_particle_advection(local, sampled, dt, updated)
    origin, rotation, speed, spin = _frame(frame_out, len(position), dtype)
    arm = _apply(rotation, advanced)
    world_position = np.where(updated[..., None], origin + arm, position)
    world_velocity = np.where(updated[..., None], speed + _apply(spin, arm) + _apply(rotation, sampled), velocity)
    world_affine = np.where(updated[..., None, None], spin + rotation @ jacobian @ rotation.swapaxes(-1, -2), affine)
    return Transfer(local, axes, relative, slope, index, inside, weight, gradient, updated, grid_mass, momentum, grid,
                    sampled, jacobian, advanced, world_position, world_velocity, world_affine)
