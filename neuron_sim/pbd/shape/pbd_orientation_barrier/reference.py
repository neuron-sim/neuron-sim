"""Unilateral XPBD lower bound on signed tetrahedral volume ratios."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class OrientationBarrierStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    volume_ratio: np.ndarray
    solvable: np.ndarray


def _geometry(vertices, inverse_det):
    first, second, third = np.moveaxis(vertices[..., 1:, :] - vertices[..., :1, :], -2, 0)
    normal = np.cross(second, third)
    ratio = np.sum(first * normal, axis=-1) * inverse_det
    tail = np.stack((normal, np.cross(third, first), np.cross(first, second)), axis=-2)
    gradients = np.concatenate((-tail.sum(axis=-2, keepdims=True), tail), axis=-2)
    return ratio, gradients * inverse_det[:, None, None]


def pbd_orientation_barrier(timestep, position, velocity, acceleration, inv_mass, reference, endpoints,
                            min_ratio, compliance, valid, constraint_valid, iterations) -> OrientationBarrierStep:
    """Predict once, then project V / Vref >= min_ratio with simultaneous, row-scaled corrections.

    Reference (P, 3) and indices (C, 4) are shared. Node state (E, P, 3)
    includes mass-scaled acceleration; inverse masses and validity are (E, P).
    Bounds, compliance and participation are (E, C). Multipliers start at zero
    each step. Report final ratios even for disabled cells (zero for singular
    references), and final solvability independent of whether the bound binds.
    Each round scales a cell's multiplier change by the reciprocal of the
    largest number of enabled cells with a response at any of its nodes,
    binding or not, before the clamp at zero, then updates the multiplier and
    moves the nodes by that same change: a plain sum over-shoots by up to a
    node's cell count, a divergent iteration on a tetrahedral mesh, while the
    scaled change keeps multiplier and motion consistent, so a compliant cell
    settles at its compliance.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if reference.shape != position.shape[1:] or endpoints.ndim != 2 or endpoints.shape[1] != 4:
        raise ValueError('expected shared reference nodes and tetrahedra')
    if endpoints.dtype.kind not in 'iu' or np.any(endpoints < 0) or np.any(endpoints >= len(reference)):
        raise ValueError('invalid tetrahedron indices')
    shape = (len(position), len(endpoints))
    if (any(array.shape != shape for array in (min_ratio, compliance, constraint_valid))
            or constraint_valid.dtype != bool):
        raise ValueError('expected per-cell bounds, compliance and boolean participation')
    if any(array.dtype != position.dtype for array in (reference, min_ratio, compliance)):
        raise TypeError('reference and parameters must match particle precision')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    projected = prediction.predicted_position.copy()
    rest = reference[endpoints]
    first, second, third = np.moveaxis(rest[:, 1:] - rest[:, :1], 1, 0)
    determinant = np.sum(first * np.cross(second, third), axis=-1)
    inverse = np.zeros_like(determinant)
    np.divide(1, determinant, out=inverse, where=determinant != 0)
    enabled = constraint_valid & valid[:, endpoints].all(axis=-1) & (determinant != 0)
    for values in (min_ratio[enabled], compliance[enabled]):
        if not np.all(np.isfinite(values) & (values >= 0)):
            raise ValueError('active bounds and compliance must be finite and nonnegative')
    alpha = np.zeros_like(compliance)
    alpha[enabled] = compliance[enabled] / (dt * dt)
    weights = np.where(valid, inv_mass, 0)[:, endpoints]
    multiplier = np.zeros_like(compliance)
    for iteration in range(iterations + 1):
        ratio, gradient = _geometry(projected[:, endpoints], inverse)
        response = np.sum(weights * np.sum(gradient * gradient, axis=-1), axis=-1)
        solvable = enabled & (response > 0)
        if iteration == iterations:
            break
        residual = ratio[solvable] - min_ratio[solvable] + alpha[solvable] * multiplier[solvable]
        change = np.zeros_like(multiplier)
        change[solvable] = -residual / (response[solvable] + alpha[solvable])
        count = np.zeros(projected.shape[:-1], projected.dtype)
        np.add.at(count, (slice(None), endpoints), np.broadcast_to(solvable[..., None], solvable.shape + (4,)))
        change *= pbd_row_scale(count[:, endpoints], change.dtype)
        updated = np.maximum(0, multiplier + change)
        correction = ((updated - multiplier)[..., None] * weights)[..., None] * gradient
        multiplier = updated
        total = np.zeros_like(projected)
        np.add.at(total, (slice(None), endpoints), correction)
        moving = total != 0
        projected[moving] += total[moving]

    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return OrientationBarrierStep(prediction.predicted_position, projected, recovered, multiplier, ratio, solvable)
