"""Compliant projection of tetrahedral Green-Lagrange shear components."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class TetShearStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray


def _reference_inverse(reference, tets):
    """Return inverse column-edge matrices; singular elements have zero response."""
    edges = reference[tets[:, 1:]] - reference[tets[:, :1]]
    first, second, third = edges.transpose(1, 0, 2)
    cofactors = np.stack((np.cross(second, third), np.cross(third, first), np.cross(first, second)), axis=1)
    determinant = (first * cofactors[:, 0]).sum(axis=-1)[:, None, None]
    return np.divide(cofactors, determinant, out=np.zeros_like(cofactors), where=determinant != 0)


def _tet_shear_gradients(points, inverse, axis_pairs):
    """Return E_ij and its (env, tet, pair, vertex, xyz) derivatives for i != j."""
    edges = points[..., 1:, :] - points[..., :1, :]
    slopes = inverse.swapaxes(-1, -2)
    directions = slopes @ edges
    left, right = axis_pairs.T
    first = directions[:, :, left]
    second = directions[:, :, right]
    strain = 0.5 * (first * second).sum(axis=-1)
    tails = 0.5 * (slopes[:, left, :, None] * second[..., None, :]
                   + slopes[:, right, :, None] * first[..., None, :])
    return strain, np.concatenate((-tails.sum(axis=-2, keepdims=True), tails), axis=-2)


def pbd_tet_shear(timestep, position, velocity, acceleration, inv_mass, reference, compliance,
                  tets, axis_pairs, valid, constraint_valid, iterations) -> TetShearStep:
    """Project (E,P,3) particles using shared reference (P,3), tets (T,4) and axis pairs (A,2).

    Each pair selects two distinct material axes numbered 0..2. Compliance and
    step-local multipliers are (E,T,A); particle and element masks are (E,P)
    and (E,T). Each round solves all (element, pair) rows synchronously and
    scales a row's multiplier change by the reciprocal of the largest number of
    rows with a positive response, whatever their strain, at any node of its
    element, then updates the multiplier and moves the nodes by that same
    change: a plain sum over-shoots by up to a node's row count, a divergent
    iteration on a tetrahedral mesh, while the scaled change keeps multiplier
    and motion consistent, so a compliant row settles at its compliance.
    """
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tetrahedron indices (T,4)')
    if np.any(tets < 0) or np.any(tets >= position.shape[1]):
        raise ValueError('particle index out of range')
    if axis_pairs.ndim != 2 or axis_pairs.shape[1] != 2 or axis_pairs.dtype.kind not in 'iu':
        raise ValueError('expected integer material axis pairs (A,2)')
    if np.any(axis_pairs < 0) or np.any(axis_pairs > 2) or np.any(axis_pairs[:, 0] == axis_pairs[:, 1]):
        raise ValueError('expected distinct material axes in 0..2')
    shape = (len(position), len(tets))
    if constraint_valid.shape != shape or constraint_valid.dtype != np.bool_:
        raise ValueError('expected boolean element validity (E,T)')
    if reference.shape != position.shape[1:] or compliance.shape != shape + (len(axis_pairs),):
        raise ValueError('expected reference (P,3) and compliance (E,T,A)')
    if reference.dtype != position.dtype or compliance.dtype != position.dtype:
        raise TypeError('reference and compliance must match particle precision')
    active = constraint_valid & valid[:, tets].all(axis=-1)
    if not np.isfinite(reference).all() or not np.isfinite(inv_mass[valid]).all():
        raise ValueError('expected finite reference coordinates and valid inverse masses')
    if not np.isfinite(compliance[active]).all() or np.any(compliance[active] < 0):
        raise ValueError('expected finite nonnegative active compliance')

    inverse = _reference_inverse(reference, tets)
    weights = np.where(active[..., None], inv_mass[:, tets], 0)[:, :, None, :]
    alpha = np.where(active[..., None], compliance, 0) / (dt * dt)
    multiplier = np.zeros_like(compliance)
    projected = prediction.predicted_position.copy()
    for _ in range(iterations):
        strain, gradients = _tet_shear_gradients(projected[:, tets], inverse, axis_pairs)
        response = (weights * (gradients**2).sum(axis=-1)).sum(axis=-1)
        delta = np.zeros_like(multiplier)
        np.divide(-(strain + alpha * multiplier), response + alpha, out=delta, where=response > 0)
        count = np.zeros(projected.shape[:-1], projected.dtype)
        solved = (response > 0).sum(axis=2).astype(projected.dtype)
        np.add.at(count, (slice(None), tets), np.broadcast_to(solved[..., None], solved.shape + (4,)))
        delta *= pbd_row_scale(count[:, tets], delta.dtype)[..., None]
        multiplier += delta
        corrections = (delta[..., None] * weights)[..., None] * gradients
        total = np.zeros_like(projected)
        np.add.at(total, (slice(None), tets), corrections.sum(axis=2))
        np.add(projected, total, out=projected, where=total != 0)
    recovered = pbd_velocity_recovery(dt, prediction.original_position, projected, inv_mass, valid)
    return TetShearStep(prediction.predicted_position, projected, recovered, multiplier)
