"""Compliant signed thickness between two bound triangle samples."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class LayerThickness(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    gap: np.ndarray
    multiplier: np.ndarray
    no_response: np.ndarray


def _thickness_gradients(points, weights):
    """Signed gap and six derivatives for (..., 2, 3, 3) face pairs."""
    edges = points[..., 1:, :] - points[..., :1, :]
    normals = np.cross(edges[..., 0, :], edges[..., 1, :])
    lengths = np.linalg.norm(normals, axis=-1)
    usable = (lengths > 0).all(axis=-1)
    divisor = np.where(usable, lengths[..., 0], 1)[..., None]
    unit = np.where(usable[..., None], normals[..., 0, :], 0) / divisor
    anchors = (weights[..., None] * points).sum(axis=-2)
    offset = anchors[..., 1, :] - anchors[..., 0, :]
    gap = (unit * offset).sum(axis=-1)
    tangent = (offset - gap[..., None] * unit) / divisor
    first, second, third = np.moveaxis(points[..., 0, :, :], -2, 0)
    opposite = np.stack((second - third, third - first, first - second), axis=-2)
    rotation = np.cross(opposite, tangent[..., None, :])
    reference = np.where(usable[..., None, None], rotation, 0) - weights[..., 0, :, None] * unit[..., None, :]
    other = weights[..., 1, :, None] * unit[..., None, :]
    return gap, np.stack((reference, other), axis=-3)


def pbd_layer_thickness(timestep, position, velocity, acceleration, inv_mass, weights, thickness,
                        compliance, bindings, valid, constraint_valid, iterations) -> LayerThickness:
    """Advance (E,P,3) nodes with mass-scaled acceleration and shared (C,2,3) bindings.

    Weights (E,C,2,3) sample the reference and opposite faces, respectively.
    The first winding orients the gap from reference to opposite. Targets,
    compliance and enable bits are (E,C). Each round scales a pair's
    multiplier change by the reciprocal of the largest number of enabled pairs
    with a response, whatever their gap, at any of its nodes, then updates the
    multiplier and moves the nodes by that same change: a plain sum over-shoots
    by up to a node's pair count, a divergent iteration on a mesh, while the
    scaled change keeps multiplier and motion consistent, so a compliant pair
    settles at its compliance.
    Report final gaps (zero for inactive or collapsed pairs), cumulative
    multipliers and final zero-response flags, including inactive rows.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if not np.isfinite(inv_mass[valid]).all():
        raise ValueError('expected finite inverse masses')
    if bindings.ndim != 3 or bindings.shape[1:] != (2, 3) or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (C,2,3) bindings')
    if np.any(bindings < 0) or np.any(bindings >= position.shape[1]):
        raise ValueError('binding index out of range')
    shape = (len(position), len(bindings))
    if (weights.shape != (*shape, 2, 3)
            or any(array.shape != shape for array in (thickness, compliance, constraint_valid))):
        raise ValueError('expected (E,C,2,3) weights and (E,C) constraint data')
    if constraint_valid.dtype != np.bool_ or any(array.dtype != dtype for array in (weights, thickness, compliance)):
        raise TypeError('expected boolean validity and constraint data in particle precision')
    active = constraint_valid & valid[:, bindings].all(axis=(-2, -1))
    pairs = bindings[active.any(axis=0)]
    if np.any(pairs[:, 0, :, None] == pairs[:, 1, None, :]):
        raise ValueError('the two layers of an active binding must have disjoint nodes')
    bary = weights[active]
    if (not np.isfinite(bary).all() or np.any((bary < 0) | (bary > 1))
            or np.any(abs(bary.sum(axis=-1) - 1) > 3 * np.finfo(dtype).eps)):
        raise ValueError('expected normalized barycentric weights')
    for values in (thickness[active], compliance[active]):
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError('expected finite nonnegative thickness and compliance')

    projected = prediction.predicted_position.copy()
    env, rows = np.nonzero(active)
    slots = (env[:, None, None], bindings[rows])
    mobility = inv_mass[slots]
    alpha = compliance[active] / (dt * dt)
    multiplier = np.zeros_like(compliance)
    gap = np.zeros_like(thickness)
    no_response = np.ones(shape, dtype=bool)
    for sweep in range(iterations + 1):
        distance, gradients = _thickness_gradients(projected[slots], bary)
        response = (mobility * (gradients**2).sum(axis=-1)).sum(axis=(-2, -1))
        if sweep == iterations:
            gap[active] = distance
            no_response[active] = response == 0
            break
        residual = distance - thickness[active] + alpha * multiplier[active]
        delta = np.zeros_like(distance)
        np.divide(-residual, response + alpha, out=delta, where=response > 0)
        count = np.zeros(projected.shape[:-1], dtype)
        np.add.at(count, slots, np.broadcast_to((response > 0)[:, None, None], mobility.shape).astype(dtype))
        delta *= pbd_row_scale(count[slots].reshape(len(delta), 6), dtype)
        multiplier[active] += delta
        total = np.zeros_like(projected)
        np.add.at(total, slots, (delta[:, None, None] * mobility)[..., None] * gradients)
        np.add(projected, total, out=projected, where=total != 0)
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return LayerThickness(prediction.predicted_position, projected, recovered, gap, multiplier, no_response)
