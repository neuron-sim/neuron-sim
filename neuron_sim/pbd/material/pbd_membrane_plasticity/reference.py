"""Compliant triangular membranes with directional plastic flow."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm
from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_shear.reference import _material_inverse
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class MembraneStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    rest: np.ndarray
    rest_metric: np.ndarray
    dissipation: np.ndarray
    failed: np.ndarray


def _membrane_modes(points, inverse):
    tangents = inverse @ (points[..., 1:, :] - points[..., :1, :])
    lengths = norm(tangents)
    divisor = np.where(lengths > 0, lengths, 1)[..., None]
    unit = tangents / divisor
    first, second = np.moveaxis(unit, -2, 0)
    cosine = np.sum(first * second, axis=-1)
    modes = np.concatenate((lengths, cosine[..., None]), axis=-1)
    normal = np.cross(tangents[..., 0, :], tangents[..., 1, :]) / divisor[..., 0, :] / divisor[..., 1, :]
    usable = (lengths > 0).all(axis=-1) & (norm(normal) > 0) & np.isfinite(modes).all(axis=-1)
    shear = np.stack((np.cross(normal, first), np.cross(second, normal)), axis=-2) / divisor
    basis = np.concatenate((-inverse.sum(axis=-1, keepdims=True), inverse), axis=-1)
    axial = basis[..., None] * unit[..., None, :]
    angular = basis.swapaxes(-1, -2) @ shear
    return modes, np.concatenate((axial, angular[..., None, :, :]), axis=-3), usable


def _rest_metric(rest):
    warp, weft, cosine = np.moveaxis(rest, -1, 0)
    mixed = warp * weft * cosine
    return np.stack((warp**2, mixed, mixed, weft**2), axis=-1).reshape(rest.shape[:-1] + (2, 2))


def _positive_metric(metric):
    determinant = metric[..., 0, 0] * metric[..., 1, 1] - metric[..., 0, 1] ** 2
    return (determinant > 0) & np.isfinite(determinant)


def pbd_membrane_plasticity(timestep, position, velocity, acceleration, inv_mass, material,
                            rest, yield_limit, flow_rate, compliance, dissipation, failed,
                            triangles, valid, constraint_valid, iterations, failure_limit=None) -> MembraneStep:
    """Advance (E,P,3) nodes and one history per (environment, face).

    UVs (E,F,3,2) follow shared indices (F,3). Mode arrays (E,F,3) store
    two tangent lengths and their signed cosine, initially (1,1,0) for
    rest. Feed rest, dissipation and failed back in stable face order.
    At prediction, absolute departure beyond an optional failure_limit
    breaks the whole face before flow. Otherwise flow relaxes the excess
    over yield_limit by min(dt * flow_rate, 1), once even for zero rounds.
    Dissipation (E,F) accumulates the elastic energy drop at fixed prediction
    with energy sum(error**2 / (2 * compliance)); compliance must be positive.
    Disabled and degenerate faces freeze history. Each XPBD round solves the
    three modes of a face as separate scalar rows from one snapshot, scales
    the face's multiplier changes by the reciprocal of the largest number of
    rows with a response (up to three per face) at any of its nodes, then
    updates the multipliers and moves the nodes by the sum of those same
    changes: a plain sum over-shoots by up to a node's row count, a divergent
    iteration on a triangle mesh, while the scaled change keeps multiplier and
    motion consistent, so a compliant face settles at its compliance. No input
    is modified.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu':
        raise ValueError('expected integer triangle triples')
    if np.any(triangles < 0) or np.any(triangles >= position.shape[1]):
        raise ValueError('particle index out of range')
    shape = (len(position), len(triangles))
    if any(mask.shape != shape or mask.dtype != np.bool_ for mask in (failed, constraint_valid)):
        raise ValueError('expected boolean face masks')
    nonnegative = (yield_limit, flow_rate) if failure_limit is None else (yield_limit, flow_rate, failure_limit)
    fields = (rest, compliance, *nonnegative)
    if material.shape != shape + (3, 2) or dissipation.shape != shape or any(
            field.shape != shape + (3,) for field in fields):
        raise ValueError('invalid face field shape')
    if any(field.dtype != position.dtype for field in (*fields, material, dissipation)):
        raise TypeError('expected matching particle and face precision')
    active = constraint_valid & ~failed & valid[:, triangles].all(axis=-1)
    if (not all(np.isfinite(field[active]).all() for field in (*fields, material, dissipation))
            or np.any(rest[active, :2] <= 0) or np.any(abs(rest[active, 2]) >= 1)
            or np.any(compliance[active] <= 0) or np.any(dissipation[active] < 0)
            or not _positive_metric(_rest_metric(rest[active])).all()
            or any(np.any(field[active] < 0) for field in nonnegative)):
        raise ValueError('invalid active material or history')

    inverse = _material_inverse(np.where(active[..., None, None], material, 0))
    projected = prediction.predicted_position.copy()
    modes, gradients, usable = _membrane_modes(projected[:, triangles], inverse)
    active &= usable
    error = modes - rest
    broken = failed.copy()
    if failure_limit is not None:
        broken |= active & (abs(error) > failure_limit).any(axis=-1)
        active &= ~broken
    target = np.clip(rest, modes - yield_limit, modes + yield_limit)
    fraction = np.minimum(dt * flow_rate, 1)
    candidate = np.where(target == rest, rest, (1 - fraction) * rest + fraction * target)
    limit = 1 - np.finfo(rest.dtype).eps / 2
    candidate[..., 2] = np.clip(candidate[..., 2], -limit, limit)
    commit = active & _positive_metric(_rest_metric(candidate))
    updated = np.where(commit[..., None], candidate, rest)
    stiffness = 1 / np.where(active[..., None], compliance, 1)
    released = (updated - rest) * (error + (modes - updated)) * stiffness / 2
    history = np.where(commit, dissipation + np.maximum(released, 0).sum(axis=-1), dissipation)

    weights = np.where(valid, inv_mass, 0)[:, triangles]
    alpha = np.where(active[..., None], compliance, 0) / (dt * dt)
    multiplier = np.zeros_like(rest)
    for iteration in range(iterations):
        if iteration:
            modes, gradients, usable = _membrane_modes(projected[:, triangles], inverse)
        response = (weights[..., None, :] * (gradients**2).sum(axis=-1)).sum(axis=-1)
        delta = np.zeros_like(rest)
        solved = (active & usable)[..., None] & (response > 0)
        np.divide(updated - modes - alpha * multiplier, response + alpha, out=delta, where=solved)
        count = np.zeros(projected.shape[:-1], projected.dtype)
        rows = solved.sum(axis=-1, dtype=projected.dtype)
        np.add.at(count, (slice(None), triangles), np.broadcast_to(rows[..., None], rows.shape + (3,)))
        delta *= pbd_row_scale(count[:, triangles], delta.dtype)[..., None]
        multiplier += delta
        correction = (delta[..., None, None] * gradients).sum(axis=-3) * weights[..., None]
        total = np.zeros_like(projected)
        np.add.at(total, (slice(None), triangles), correction)
        np.add(projected, total, out=projected, where=total != 0)
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return MembraneStep(prediction.predicted_position, projected, recovered, multiplier, updated,
                        _rest_metric(updated), history, broken)
