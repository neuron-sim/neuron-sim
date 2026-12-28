"""Quadratic MPM with periodic images and normalized finite support."""

from math import prod
from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.static import node_floor
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection
from neuron_sim.mpm.core.mpm_quadratic_transfer.reference import _OFFSETS


class Transfer(NamedTuple):
    node_index: np.ndarray
    neighbor_valid: np.ndarray
    weight_sum: np.ndarray
    weight: np.ndarray
    weight_gradient: np.ndarray
    relative: np.ndarray
    updated: np.ndarray
    grid_mass: np.ndarray
    grid_momentum: np.ndarray
    grid_velocity: np.ndarray
    particle_velocity_new: np.ndarray
    particle_affine_new: np.ndarray
    particle_position: np.ndarray


def _reciprocal(value):
    """``1 / value`` rounded once to ``value``'s dtype, as the kernel's immediate operands are; 0 where value is 0."""
    value = np.asarray(value)
    return np.divide(1, value.astype(float), out=np.zeros(value.shape), where=value > 0).astype(value.dtype)


def _wrap(local, period, where=True):
    """The remainder of ``local`` in [0, period) where ``where`` holds; ``local`` elsewhere.

    The kernel's operations in its order, rounded to ``local``'s precision: a count of periods floored from the
    product with the rounded reciprocal of the period, the remainder ``local - turns * period`` with the product
    rounded, a period back either way, and a remainder equal to the period, the seam, folded to 0. The exact
    remainder of ``np.remainder`` is not what the kernel computes: with spacing 0.1 and 7 nodes (period 0.7, not a
    float32 number) a point one ulp below 3 periods has the exact remainder 0.7 - 6e-8, while its count is 3 and
    3 * period rounds to the point itself, remainder 0. Both wrap within rounding, a period apart.
    """
    dtype = local.dtype
    period = np.asarray(period, dtype)
    inverse = _reciprocal(period)
    with np.errstate(invalid='ignore'):
        turns = np.floor(local * inverse) + dtype.type(0)
        rest = local - turns * period
        rest = rest - (rest >= period).astype(dtype) * period
        rest = rest + (rest < 0).astype(dtype) * period
        rest = rest - (rest >= period).astype(dtype) * period
    return np.where(where, rest, local)


def _mixed_stencil(coord, active, shape, periodic, spacing):
    """Normalize each factor of the tensor product, differentiating its denominator."""
    dtype = coord.dtype
    overlap = active & (periodic | ((coord >= -1.5) & (coord < shape.astype(dtype) + 0.5))).all(-1)
    coord = np.where(overlap[..., None], coord, 0)
    base = np.floor(coord - 0.5).astype(np.intp)
    nodes = base[..., None, :] + np.arange(3)[:, None]
    distance = nodes.astype(dtype) - coord[..., None, :]
    nodes[..., periodic] %= shape[periodic]
    inside = overlap[..., None, None] & (nodes >= 0) & (nodes < shape)
    delta = -distance[..., 1, :]
    left, right = 0.5 - delta, 0.5 + delta
    basis = np.stack((0.5 * left**2, 0.75 - delta**2, 0.5 * right**2), axis=-2)
    slope = np.stack((-left, -2 * delta, right), axis=-2)
    basis[~inside] = slope[~inside] = 0
    moment = basis * distance
    for axis in np.flatnonzero(periodic & (shape < 3)):
        for slot in range(shape[axis], 3):
            for field in (basis, slope, moment):
                field[..., slot % shape[axis], axis] += field[..., slot, axis]
                field[..., slot, axis] = 0
            inside[..., slot, axis] = False

    total = basis.sum(-2, keepdims=True)
    denominator = np.where(total > 0, total, 1)
    np.divide(moment, basis, out=moment, where=basis > 0)
    basis /= denominator
    slope = (slope - basis * slope.sum(-2, keepdims=True)) / denominator / spacing
    axes = np.arange(3)
    valid = inside[..., _OFFSETS, axes].all(-1)
    xyz = nodes[..., _OFFSETS, axes]
    flat = (xyz[..., 0] * shape[1] + xyz[..., 1]) * shape[2] + xyz[..., 2]
    index = np.where(valid, flat, -1).astype(np.int32)
    factors = basis[..., _OFFSETS, axes]
    weight = factors.prod(-1)
    gradient = slope[..., _OFFSETS, axes] * factors[..., [1, 2, 0]] * factors[..., [2, 0, 1]]
    relative = np.where(weight[..., None] > 0, moment[..., _OFFSETS, axes] * spacing, 0)
    return index, valid, total[..., 0, :].prod(-1), weight, gradient, relative


def run(position, mass, velocity, affine, valid, origin, spacing, grid_shape, periodic, dt) -> Transfer:
    """Scatter affine momentum, sample velocity and its spatial derivative, then advect.

    Particle axes are (env, particle); grids and the 27 slots use z-fastest
    order. The first slot per node holds the merged weight, physical gradient
    and weighted mean image displacement. Missing indices are -1. weight_sum
    precedes normalization. Unsupported particles retain all state. Only
    periodic axes wrap, with period node count times spacing. A node whose mass
    is at most ``mpm_grid_update.static.node_floor`` (eps**3 of the lightest
    scattering particle) has velocity 0.
    """
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in (mass, velocity, affine)):
        raise TypeError('particle fields must share float32 or float64 precision')
    if valid.dtype != np.bool_ or valid.ndim != 2 or mass.shape != valid.shape:
        raise ValueError('expected mass and boolean validity on (env, particle)')
    if position.shape != (*mass.shape, 3) or velocity.shape != position.shape or affine.shape != (*position.shape, 3):
        raise ValueError('inconsistent particle shapes')
    shape, periodic = np.asarray(grid_shape), np.asarray(periodic)
    if periodic.shape != (3,) or periodic.dtype != np.bool_:
        raise ValueError('expected three boolean periodic flags')
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < periodic):
        raise ValueError('expected nonnegative node counts, positive on periodic axes')
    count = prod(map(int, shape))
    if count > np.iinfo(np.int32).max:
        raise ValueError('node count exceeds int32 indexing')
    shape = shape.astype(np.intp)
    origin, spacing = np.asarray(origin, dtype=dtype), np.asarray(spacing, dtype=dtype)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('expected finite xyz origin')
    if spacing.shape not in ((), (3,)) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('expected positive finite scalar or xyz spacing')

    active = valid & (mass > 0)
    period = shape.astype(dtype) * spacing
    local = np.where(active[..., None], position, origin) - origin
    local[..., periodic] = _wrap(local[..., periodic], period[periodic])
    # the kernel's coordinate: the product with the reciprocal of the spacing rounded to the dtype, not the quotient;
    # they differ by an ulp, and at a half-node (local 0.65, spacing 0.1: 6.5 or 6.4999995) the stencil a node apart
    coord = local * _reciprocal(spacing)
    index, inside, total, weight, gradient, relative = _mixed_stencil(coord, active, shape, periodic, spacing)
    updated = (weight > 0).any(-1)
    grid_mass = np.zeros((len(position), count), dtype=dtype)
    momentum = np.zeros((*grid_mass.shape, 3), dtype=dtype)
    source = np.nonzero(weight > 0)
    env, particle, _ = source
    target = env, index[source]
    amount = mass[env, particle] * weight[source]
    speed = velocity[env, particle] + np.einsum('nij,nj->ni', affine[env, particle], relative[source])
    np.add.at(grid_mass, target, amount)
    np.add.at(momentum, target, amount[:, None] * speed)
    held = grid_mass > node_floor(mass, updated)
    grid_velocity = np.zeros_like(momentum)
    grid_velocity[held] = momentum[held] / grid_mass[held, None]
    sampled = mpm_grid_to_particle(grid_velocity, index, weight, updated, inside)
    new_velocity = np.where(updated[..., None], sampled, velocity)
    new_affine = affine.copy()
    new_affine[updated] = 0
    np.add.at(new_affine, (env, particle), grid_velocity[target][..., None] * gradient[source][:, None, :])
    advanced = mpm_particle_advection(position, new_velocity, dt, updated)
    wrap = updated[..., None] & periodic
    displacement = np.where(wrap, advanced, origin) - origin
    outside = wrap & ((displacement < 0) | (displacement >= period))
    # origin + a remainder just below the period can round to the upper face itself (origin 2, period 1.5:
    # 2 + (1.5 - 2**-23) is 3.5); that is the seam too, so the particle goes on the lower face, the origin.
    moved = origin + _wrap(displacement, period, outside)
    moved = np.where(moved - origin < period, moved, origin)
    advanced = np.where(outside, moved, advanced)
    return Transfer(index, inside, total, weight, gradient, relative, updated, grid_mass, momentum, grid_velocity,
                    new_velocity, new_affine, advanced)
