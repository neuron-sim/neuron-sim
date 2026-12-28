"""Batched compliant constraints on mass-weighted particle centroids."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class RegionCentroid(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    centroid: np.ndarray
    error: np.ndarray
    multiplier: np.ndarray
    support_reaction: np.ndarray
    no_response: np.ndarray


def pbd_region_centroid(timestep, position, velocity, acceleration, mass, membership,
                        target, compliance, fixed, valid, iterations) -> RegionCentroid:
    """Project shared (R,P) regions toward per-step (E,R,3) targets.

    Particle vectors are (E,P,3), acceleration is mass-scaled, and mass and
    masks are (E,P). Valid fixed particles contribute to the centroid but
    not mobility. Each Jacobi round scales a region's multiplier change by the
    reciprocal of the largest number of solved regions at any of its mobile
    members, then updates the multiplier, the reaction and the particles by
    that same change: a plain sum over-shoots by up to a particle's region
    count, a divergent iteration on a mesh, while the scaled change keeps
    multiplier and motion consistent, so a compliant region settles at its
    compliance. Compliance
    is (E,R,3); multipliers start at zero. Error is final centroid minus
    target, zero for empty regions. Empty and immovable regions report
    no_response (E,R). Support reaction is the (E,P,3) force exerted by
    supports on fixed particles to cancel their centroid constraint forces.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if fixed.shape != position.shape[:2] or fixed.dtype != np.bool_ or mass.shape != fixed.shape:
        raise ValueError('expected (E,P) mass and boolean fixed mask')
    prediction = pbd_predict(dt, position, velocity, (~fixed).astype(dtype), acceleration, (0, 0, 0), valid)
    if membership.ndim != 2 or membership.shape[1] != position.shape[1] or membership.dtype != np.bool_:
        raise ValueError('expected boolean (R,P) membership')
    if target.shape != (len(position), len(membership), 3) or compliance.shape != target.shape:
        raise ValueError('expected (E,R,3) target and compliance')
    if any(array.dtype != dtype for array in (mass, target, compliance)):
        raise TypeError('mass, target and compliance must match particle precision')
    if not np.isfinite(mass[valid]).all() or np.any(mass[valid] <= 0):
        raise ValueError('valid particles require finite positive mass')

    weights = np.where(membership, np.where(valid, mass, 0)[:, None, :], 0)
    total = weights.sum(axis=-1, keepdims=True)
    occupied = total > 0
    weights /= np.where(occupied, total, 1)
    if np.any(occupied & (~np.isfinite(target) | ~np.isfinite(compliance) | (compliance < 0))):
        raise ValueError('nonempty regions require finite targets and finite nonnegative compliance')
    goal = np.where(occupied, target, 0)
    inv_mass = np.divide(1, mass, out=np.zeros_like(mass), where=prediction.dynamic)
    mobility = weights * inv_mass[:, None, :]
    response = (weights * mobility).sum(axis=-1, keepdims=True)
    solve = response > 0
    alpha = np.where(solve, compliance, 0) / (dt * dt)
    denominator = np.where(solve, response + alpha, 1)
    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(target)
    # A solved region is one row for each of its mobile members, whatever the size of its residual.
    count = (solve & membership & prediction.dynamic[:, None, :]).sum(axis=1).astype(dtype)
    share = pbd_row_scale(np.where(membership, count[:, None, :], 0), dtype)[..., None]
    for _ in range(iterations):
        residual = weights @ projected - goal + alpha * multiplier
        change = np.where(solve, -residual / denominator, 0) * share
        multiplier += change
        correction = mobility.swapaxes(1, 2) @ change
        projected[prediction.dynamic] += correction[prediction.dynamic]

    centroid = weights @ projected
    reaction = np.zeros_like(position)
    reaction[prediction.fixed] = -(weights.swapaxes(1, 2) @ multiplier)[prediction.fixed] / (dt * dt)
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return RegionCentroid(prediction.predicted_position, projected, recovered, centroid, centroid - goal,
                          multiplier, reaction, ~solve[..., 0])
