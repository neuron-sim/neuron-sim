"""Coupled XPBD contraction along two transverse tetrahedral material axes."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.material.pbd_tet_shear.reference import _reference_inverse
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class TransverseContractionStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    reaction: np.ndarray
    no_response: np.ndarray
    bad_env: np.ndarray


def _constraints(points, slopes, contraction):
    """Return engineering-strain residuals, four-node derivatives and differentiability."""
    mapped = slopes @ (points[..., 1:, :] - points[..., :1, :])
    stretch = np.sqrt((mapped * mapped).sum(axis=-1))
    unit = np.divide(mapped, stretch[..., None], out=np.zeros_like(mapped), where=stretch[..., None] > 0)
    basis = np.concatenate((-slopes.sum(axis=-1, keepdims=True), slopes), axis=-1)
    derivatives = basis[..., None] * unit[..., None, :]
    residual = stretch[..., 1:] - 1 + contraction * (stretch[..., :1] - 1)
    gradient = derivatives[:, :, 1:] + contraction[..., None, None] * derivatives[:, :, :1]
    defined = (stretch[..., 1:] > 0) & ((stretch[..., :1] > 0) | (contraction == 0))
    return residual, gradient, defined


def _increment(response, residual, alpha, multiplier, defined):
    """Eliminate the first row, substituting an identity equation for each immobile row."""
    diagonal = response.diagonal(axis1=-2, axis2=-1)
    mobile = defined & (diagonal > 0)
    first, second = np.moveaxis(np.where(mobile, diagonal + alpha, 1), -1, 0)
    cross = np.where(mobile.all(axis=-1), response[..., 0, 1], 0)
    rhs = np.where(mobile, -residual - alpha * multiplier, 0)
    ratio = cross / first
    pivot = second - ratio * cross
    singular = pivot <= 16 * np.finfo(response.dtype).eps * second
    right = (rhs[..., 1] - ratio * rhs[..., 0]) / np.where(singular, 1, pivot)
    left = rhs[..., 0] / first - ratio * right
    skipped = ~mobile | singular[..., None]
    return np.where(skipped, 0, np.stack((left, right), axis=-1)), skipped


def pbd_transverse_contraction(timestep, position, velocity, acceleration, inv_mass, reference, contraction,
                               compliance, tets, valid, constraint_valid, iterations,
                               material_axes=None) -> TransverseContractionStep:
    """Project (E,P,3) nodes with shared reference (P,3) and tetrahedra (T,4).

    Rows of material_axes (T,3,3) are axial then transverse, default xyz.
    Each (E,T,2) row enforces stretch_i - 1 + contraction_i*(stretch_0 - 1)
    with its own compliance. Multipliers start at zero. no_response marks rows
    skipped in any round for singular reference, undefined stretch derivative,
    zero weighted gradient or singular joint solve. Disabled rows are unmarked.
    Reaction is the balancing fixed-node force. Bad live numeric data zero
    the environment; malformed shared inputs raise before projection. The
    two rows of a tet are one joint solve; each Jacobi round scales both rows'
    multiplier changes by the reciprocal of the largest number of tets with a
    solved row at any node of the tet, then updates the multipliers, moves the
    nodes and books the reaction with that same change: a plain sum
    over-shoots by up to a node's tet count, a divergent iteration on a tet
    mesh, while the scaled change keeps multipliers and motion consistent, so
    a compliant row settles at its compliance.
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
    if contraction.shape != shape + (2,) or compliance.shape != contraction.shape:
        raise ValueError('expected contraction and compliance (E,T,2)')
    fields = (velocity, acceleration, inv_mass, reference, contraction, compliance)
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
    parameters = np.isfinite(contraction) & np.isfinite(compliance) & (compliance >= 0)
    bad |= (enabled & ~parameters.all(axis=-1)).any(axis=1)
    enabled &= ~bad[:, None]
    usable = valid & ~bad[:, None]
    weights = np.where(usable, inv_mass, 0)
    prediction = pbd_predict(dt, position, velocity, (weights > 0).astype(dtype), acceleration, (0, 0, 0), usable)
    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(compliance)
    reaction = np.zeros_like(position)
    no_response = np.zeros_like(compliance, dtype=bool)
    alpha = np.where(enabled[..., None], compliance, 0) / (dt * dt)
    contraction = np.where(enabled[..., None], contraction, 0)
    for _ in range(iterations):
        residual, gradient, defined = _constraints(projected[:, tets], slopes, contraction)
        weighted = gradient * weights[:, tets][:, :, None, :, None]
        response = weighted.reshape(*shape, 2, 12) @ gradient.reshape(*shape, 2, 12).swapaxes(-1, -2)
        delta, skipped = _increment(response, residual, alpha, multiplier, defined & enabled[..., None])
        no_response |= enabled[..., None] & skipped
        count = np.zeros(projected.shape[:-1], dtype)
        solved = (~skipped).any(axis=-1).astype(dtype)
        np.add.at(count, (slice(None), tets), np.broadcast_to(solved[..., None], solved.shape + (4,)))
        delta *= pbd_row_scale(count[:, tets], dtype)[..., None]
        multiplier += delta
        load = np.zeros_like(projected)
        np.add.at(load, (slice(None), tets), (delta[..., None, None] * gradient).sum(axis=2))
        change = weights[..., None] * load
        np.add(projected, change, out=projected, where=change != 0)
        reaction[prediction.fixed] -= load[prediction.fixed]
    recovered = pbd_velocity_recovery(dt, position, projected, weights, usable)
    return TransverseContractionStep(prediction.predicted_position, projected, recovered, multiplier,
                                     reaction / (dt * dt), no_response, bad)
