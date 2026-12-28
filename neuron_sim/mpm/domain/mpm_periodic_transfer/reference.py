"""Quadratic APIC on a Cartesian grid with independently periodic axes."""

from math import prod
from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import node_floor
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection
from neuron_sim.mpm.core.mpm_quadratic_transfer.reference import _OFFSETS


class Transfer(NamedTuple):
    node_index: np.ndarray
    neighbor_valid: np.ndarray
    weight: np.ndarray
    relative: np.ndarray
    updated: np.ndarray
    grid_mass: np.ndarray
    grid_momentum: np.ndarray
    grid_velocity: np.ndarray
    particle_velocity_new: np.ndarray
    particle_affine_new: np.ndarray
    particle_position: np.ndarray
    crossings: np.ndarray


def _wrap(local, period):
    """Whole periods below ``local`` and the remainder in [0, period), from the same floor.

    The kernel's operations in its order, rounded to ``local``'s precision: a count of periods floored from the
    product with the rounded reciprocal of the period, the remainder ``local - turns * period`` with the product
    rounded, one turn more or less where it leaves [0, period), and a remainder equal to the period, the seam (a
    coordinate a fraction of an ulp below a face), one more turn and 0. The exact remainder of ``np.divmod`` is not
    what the kernel computes: with spacing 0.1 and 7 nodes (period 0.7, not a float32 number) a point one ulp below
    3 periods has the exact remainder 0.7 - 6e-8 with 2 turns, while its count is 3 and 3 * period rounds to the
    point itself, remainder 0. Both wrap within rounding, a period apart.
    """
    dtype = local.dtype
    period = np.asarray(period, dtype)
    inverse = (1 / period.astype(float)).astype(dtype)
    with np.errstate(invalid='ignore'):
        turns = np.floor(local * inverse) + dtype.type(0)
        rest = local - turns * period
        correction = (rest >= period).astype(dtype) - (rest < 0).astype(dtype)
        turns = turns + correction
        rest = rest - correction * period
        seam = (rest >= period).astype(dtype)
        return turns + seam, rest - seam * period


def _neighbors(coord, active, shape, periodic):
    """Take moments on the image grid, then merge aliases along each axis."""
    dtype = coord.dtype
    overlap = active & (periodic | ((coord >= -1.5) & (coord < shape.astype(dtype) + 0.5))).all(-1)
    coord = np.where(overlap[..., None], coord, 0)
    base = np.floor(coord - 0.5).astype(np.intp)
    nodes = base[..., None, :] + np.arange(3)[:, None]
    distance = nodes.astype(dtype) - coord[..., None, :]
    delta = -distance[..., 1, :]
    basis = np.stack((0.5 * (0.5 - delta)**2, 0.75 - delta**2, 0.5 * (0.5 + delta)**2), axis=-2)
    nodes = np.where(periodic, nodes % shape, nodes)
    inside = overlap[..., None, None] & (nodes >= 0) & (nodes < shape)
    basis[~inside] = 0
    total = basis.sum(axis=-2, keepdims=True)
    np.divide(basis, total, out=basis, where=total > 0)
    center = (basis * distance).sum(axis=-2)
    variance = (basis * (distance - center[..., None, :])**2).sum(axis=-2)

    first = basis * distance
    for axis in np.flatnonzero(periodic & (shape < 3)):
        for slot in range(shape[axis], 3):
            target = slot % shape[axis]
            basis[..., target, axis] += basis[..., slot, axis]
            first[..., target, axis] += first[..., slot, axis]
            inside[..., slot, axis] = False
    np.divide(first, basis, out=first, where=basis > 0)
    axes = np.arange(3)
    valid = inside[..., _OFFSETS, axes].all(-1)
    xyz = nodes[..., _OFFSETS, axes]
    flat = (xyz[..., 0] * shape[1] + xyz[..., 1]) * shape[2] + xyz[..., 2]
    index = np.where(valid, flat, -1).astype(np.int32)
    weight = np.where(valid, basis[..., _OFFSETS, axes].prod(-1), 0)
    offset = np.where(weight[..., None] > 0, first[..., _OFFSETS, axes], 0)
    return index, valid, weight, offset, center, variance


def run(position, mass, velocity, affine, valid, origin, spacing, grid_shape, periodic, dt, crossings=None) -> Transfer:
    """Scatter, fit grid velocities at image positions and advect in one step.

    Periods are node counts times spacing. The first of 27 z-fastest slots
    for each node stores summed weight and its weighted mean physical offset.
    Missing slots have index -1. Nonperiodic axes truncate and renormalize.
    Invalid, nonpositive-mass and unsupported particles keep all their state.
    Signed int64 crossings (env, particle, xyz) accumulate from zero by default;
    pass the returned counts together with the wrapped positions next step.
    A node whose mass is at most ``mpm_grid_update.static.node_floor`` (eps**3
    of the lightest scattering particle) has velocity 0.
    """
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in (mass, velocity, affine)):
        raise TypeError('particle fields must share float32 or float64 precision')
    if valid.dtype != np.bool_ or valid.ndim != 2 or mass.shape != valid.shape:
        raise ValueError('expected mass and boolean validity on (env, particle)')
    if position.shape != (*mass.shape, 3) or velocity.shape != position.shape or affine.shape != (*position.shape, 3):
        raise ValueError('inconsistent particle shapes')
    if crossings is None:
        crossings = np.zeros(position.shape, np.int64)
    if crossings.shape != position.shape or crossings.dtype != np.int64:
        raise ValueError('expected int64 crossings on (env, particle, xyz)')
    shape = np.asarray(grid_shape)
    periodic = np.asarray(periodic)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 1):
        raise ValueError('expected three positive node counts')
    count = prod(map(int, shape))
    if count > np.iinfo(np.int32).max:
        raise ValueError('node count exceeds int32 indexing')
    shape = shape.astype(np.intp)
    if periodic.shape != (3,) or periodic.dtype != np.bool_:
        raise ValueError('expected three boolean periodic flags')
    origin = np.asarray(origin, dtype=dtype)
    spacing = np.asarray(spacing, dtype=dtype)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('expected finite xyz origin')
    if spacing.shape not in ((), (3,)) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('expected positive finite scalar or xyz spacing')

    active = valid & (mass > 0)
    period = shape.astype(dtype) * spacing
    local = np.where(active[..., None], position, origin) - origin
    local[..., periodic] = _wrap(local[..., periodic], period[periodic])[1]
    # the kernel's coordinate: the product with the reciprocal of the spacing rounded to the dtype, not the quotient
    # (an ulp apart; at a half-node the stencil a node apart, as in mpm_mixed_boundary)
    coord = local * (1 / spacing.astype(float)).astype(dtype)
    index, inside, weight, offset, center, variance = _neighbors(coord, active, shape, periodic)
    relative = offset * spacing
    updated = (weight > 0).any(-1)
    grid_mass = np.zeros((len(position), count), dtype=dtype)
    momentum = np.zeros((*grid_mass.shape, 3), dtype=dtype)
    env, particle, slot = np.nonzero(weight > 0)
    target = env, index[env, particle, slot]
    amount = mass[env, particle] * weight[env, particle, slot]
    speed = velocity[env, particle] + np.einsum('nij,nj->ni', affine[env, particle], relative[env, particle, slot])
    np.add.at(grid_mass, target, amount)
    np.add.at(momentum, target, amount[:, None] * speed)
    held = grid_mass > node_floor(mass, updated)
    grid_velocity = np.zeros_like(momentum)
    grid_velocity[held] = momentum[held] / grid_mass[held, None]

    samples = grid_velocity[np.arange(len(position))[:, None, None], index]
    mean = weight[..., None, :] @ samples
    weighted = weight[..., None] * (offset - center[..., None, :])
    cross = (samples - mean).swapaxes(-1, -2) @ weighted
    slope = np.zeros_like(affine)
    np.divide(cross, variance[..., None, :], out=slope, where=variance[..., None, :] > 0)
    recovered = mean[..., 0, :] - np.einsum('...ij,...j->...i', slope, center)
    new_velocity = np.where(updated[..., None], recovered, velocity)
    new_affine = np.where(updated[..., None, None], slope / spacing, affine)
    advanced = mpm_particle_advection(position, new_velocity, dt, updated)
    wrap = updated[..., None] & periodic
    local = np.where(wrap, advanced, origin) - origin
    turns, remainder = _wrap(local, period)
    advanced = np.where(wrap & ((local < 0) | (local >= period)), origin + remainder, advanced)
    return Transfer(index, inside, weight, relative, updated, grid_mass, momentum, grid_velocity,
                    new_velocity, new_affine, advanced, crossings + turns.astype(np.int64))
