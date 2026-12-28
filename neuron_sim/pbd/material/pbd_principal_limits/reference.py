"""Coupled XPBD intervals on the three material normal strains of a tetrahedron."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.material.pbd_tet_shear.reference import _reference_inverse
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class PrincipalLimitsStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    reaction: np.ndarray
    no_response: np.ndarray
    bad_env: np.ndarray


def _strain_gradients(points, slopes):
    """Return diagonal Green strains and derivatives (E,T,axis,vertex,xyz)."""
    directions = slopes @ (points[..., 1:, :] - points[..., :1, :])
    strain = 0.5 * ((directions * directions).sum(axis=-1) - 1)
    coefficients = np.concatenate((-slopes.sum(axis=-1, keepdims=True), slopes), axis=-1)
    return strain, coefficients[..., None] * directions[..., None, :]


def _project(response, strain, lower, upper, alpha, previous):
    """Solve each linearized box by testing free/lower/upper KKT states together."""
    shape = strain.shape
    mobile = response.diagonal(axis1=-2, axis2=-1) > 0
    offset = strain - (response @ previous[..., None])[..., 0]
    states = np.indices((3, 3, 3)).reshape(3, -1).T
    active = states != 0
    target = np.where(states == 1, lower[..., None, :], upper[..., None, :])
    rhs = np.where(active, target - offset[..., None, :], 0)
    identity = np.eye(3, dtype=strain.dtype)
    system = response + identity * alpha[..., None, :]
    blocks = np.where(active[:, :, None] & active[:, None, :], system[..., None, :, :], identity)
    factors, failed = _chol.factor(blocks.reshape(-1, 3, 3))
    pivots = factors.diagonal(axis1=1, axis2=2) ** 2
    cutoff = 16 * np.finfo(strain.dtype).eps * blocks.reshape(-1, 3, 3).diagonal(axis1=1, axis2=2)
    failed |= (pivots <= cutoff).any(axis=1)
    factors[failed] = identity
    candidates = _chol.solve(factors, rhs.reshape(-1, 3)).reshape(rhs.shape)
    free = offset[..., None, :] + candidates @ response.swapaxes(-1, -2)
    inside = (free >= lower[..., None, :]) & (free <= upper[..., None, :])
    signed = np.where(states == 1, candidates > 0, candidates < 0)
    feasible = np.where(active, signed & mobile[..., None, :], inside | ~mobile[..., None, :])
    accepted = feasible.all(axis=-1) & ~failed.reshape(shape[:-1] + (27,))
    index = accepted.argmax(axis=-1)
    solution = np.take_along_axis(candidates, index[..., None, None], axis=-2)[..., 0, :]
    solved = accepted.any(axis=-1)
    return np.where(solved[..., None], solution, previous), ~solved | ~mobile.any(axis=-1)


def pbd_principal_limits(timestep, position, velocity, acceleration, inv_mass, reference, lower, upper,
                         compliance, tets, valid, constraint_valid, iterations,
                         material_axes=None) -> PrincipalLimitsStep:
    """Project (E,P,3) particles against shared reference (P,3) and tets (T,4).

    Optional (T,3,3) rows are orthonormal reference axes, defaulting to xyz.
    Bounds, compliance and signed multipliers (positive for lower) are (E,T,3).
    Each Jacobi round sums the loads at a node and divides the sum by the
    number of enabled rows with a response at the node, binding or not: a
    tet's three coupled axes are one row, counted when any axis has a
    positive response, solved or skipped. A plain sum over-shoots by up to
    a node's row count, a divergent iteration on a tet mesh. Multipliers
    and the reaction, the balancing support force on fixed nodes, take the
    unaveraged loads. Immobile axes are excluded; singular active sets
    may reduce to a feasible subset, otherwise the block keeps its old state.
    no_response marks enabled elements skipped in any round. Invalid numeric
    particle or enabled limit data zero the entire environment and set bad_env.
    """
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive scalar timestep')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if position.ndim != 3 or position.shape[-1] != 3 or any(
            field.shape != position.shape for field in (velocity, acceleration)):
        raise ValueError('expected particle vectors (E,P,3)')
    if valid.shape != position.shape[:2] or valid.dtype != np.bool_ or inv_mass.shape != valid.shape:
        raise ValueError('expected particle weights and boolean validity (E,P)')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu' or np.any(
            (tets < 0) | (tets >= position.shape[1])):
        raise ValueError('expected in-range integer tetrahedra (T,4)')
    shape = (len(position), len(tets))
    if constraint_valid.shape != shape or constraint_valid.dtype != np.bool_:
        raise ValueError('expected boolean element validity (E,T)')
    if reference.shape != position.shape[1:] or not np.isfinite(reference).all():
        raise ValueError('expected finite reference (P,3)')
    if any(field.shape != shape + (3,) for field in (lower, upper, compliance)):
        raise ValueError('expected limits and compliance (E,T,3)')
    fields = (velocity, acceleration, inv_mass, reference, lower, upper, compliance)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise TypeError('expected matching float32 or float64 arrays')
    slopes = _reference_inverse(reference, tets).swapaxes(-1, -2)
    if material_axes is not None:
        if material_axes.shape != slopes.shape or material_axes.dtype != dtype or not np.allclose(
                material_axes @ material_axes.swapaxes(-1, -2), np.eye(3), atol=16 * np.finfo(dtype).eps, rtol=0):
            raise ValueError('expected orthonormal material axes (T,3,3) in particle precision')
        slopes = material_axes @ slopes

    enabled = constraint_valid & valid[:, tets].all(axis=-1)
    numeric = np.isfinite(position) & np.isfinite(velocity) & np.isfinite(acceleration)
    bad = (valid & (~numeric.all(axis=-1) | ~np.isfinite(inv_mass) | (inv_mass < 0))).any(axis=1)
    limits = np.isfinite(lower) & np.isfinite(upper) & np.isfinite(compliance) & (lower <= upper) & (compliance >= 0)
    bad |= (enabled & ~limits.all(axis=-1)).any(axis=1)
    enabled &= ~bad[:, None]
    usable = valid & ~bad[:, None]
    weights = np.where(usable, inv_mass, 0)
    prediction = pbd_predict(dt, position, velocity, (weights > 0).astype(dtype), acceleration, (0, 0, 0), usable)
    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(compliance)
    reaction = np.zeros_like(position)
    no_response = np.zeros(shape, bool)
    alpha = np.where(enabled[..., None], compliance, 0) / (dt * dt)
    lower = np.where(enabled[..., None], lower, 0)
    upper = np.where(enabled[..., None], upper, 0)
    masses = np.where(enabled[..., None], weights[:, tets], 0)
    for _ in range(iterations):
        strain, gradients = _strain_gradients(projected[:, tets], slopes)
        weighted = gradients * masses[..., None, :, None]
        response = weighted.reshape(*shape, 3, 12) @ gradients.reshape(*shape, 3, 12).swapaxes(-1, -2)
        updated, skipped = _project(response, strain, lower, upper, alpha, multiplier)
        no_response |= enabled & skipped
        load = np.zeros_like(projected)
        delta = updated - multiplier
        np.add.at(load, (slice(None), tets), (delta[..., None, None] * gradients).sum(axis=2))
        solved = enabled & (response.diagonal(axis1=-2, axis2=-1) > 0).any(axis=-1)
        count = np.zeros(projected.shape[:-1], dtype)
        np.add.at(count, (slice(None), tets), np.broadcast_to(solved[..., None], solved.shape + (4,)))
        change = weights[..., None] * (load * np.reciprocal(np.maximum(count, 1))[..., None])
        np.add(projected, change, out=projected, where=change != 0)
        reaction[prediction.fixed] -= load[prediction.fixed]
        multiplier = updated
    recovered = pbd_velocity_recovery(dt, position, projected, weights, usable)
    return PrincipalLimitsStep(prediction.predicted_position, projected, recovered, multiplier,
                               reaction / (dt * dt), no_response, bad)
