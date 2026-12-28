"""Compliant shear locking between two yarns in a triangular UV chart."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.material.pbd_surface_fiber.reference import _fiber_coefficients
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class WeaveLockStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    angle: np.ndarray


def _weave_gradients(points, coefficients):
    """Return the unsigned angle and its three nodal derivatives."""
    edges = points[..., 1:, :] - points[..., :1, :]
    slopes = coefficients[..., 1:]
    tangents = slopes @ edges
    lengths = np.hypot.reduce(tangents, axis=-1, keepdims=True)
    scale = np.where(lengths > 0, lengths, 1)
    first, second = np.moveaxis(tangents / scale, -2, 0)
    normal = np.cross(first, second)
    sine = np.hypot.reduce(normal, axis=-1)
    regular = np.any(np.cross(edges[..., 0, :], edges[..., 1, :]) != 0, axis=-1) & (sine > 0)
    angle = np.where(regular, np.arctan2(sine, np.sum(first * second, axis=-1)), 0)
    axis = np.divide(normal, sine[..., None], out=np.zeros_like(normal), where=regular[..., None])
    derivatives = np.stack((np.cross(first, axis), np.cross(axis, second)), axis=-2) / scale
    return angle, coefficients.swapaxes(-1, -2) @ derivatives


def pbd_weave_lock(timestep, position, velocity, acceleration, inv_mass, material, directions,
                   lower, upper, compliance, triangles, valid, constraint_valid, iterations) -> WeaveLockStep:
    """Project yarn angles in radians by simultaneous XPBD rounds.

    Shared triangles (F,3) index particles (E,P,3). Each UV chart (E,F,3,2)
    has two directed UV rows (E,F,2,2) and bounds (E,F). Compliance and
    nonnegative multipliers (E,F,2) are ordered lower, upper. Multipliers
    start at zero each step. Disabled and singular faces report zero angles.
    Each Jacobi round scales the change of a face's net multiplier (lower
    minus upper) toward its one-sided solve by the reciprocal of the largest
    number of faces with a response, inside the band or not, at any of its
    nodes, splits the net multiplier back into its sides and moves the nodes
    by that same change: a plain sum over-shoots by up to a node's face count, a
    divergent iteration on a triangle mesh, while the scaled change keeps
    multipliers and motion consistent, so a compliant face settles at its
    compliance.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if (triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu'
            or np.any(triangles < 0) or np.any(triangles >= position.shape[1])):
        raise ValueError('expected three in-range particle indices per face')
    shape = (len(position), len(triangles))
    if constraint_valid.shape != shape or constraint_valid.dtype != bool:
        raise ValueError('expected boolean face validity')
    fields = (material, directions, lower, upper, compliance)
    if (material.shape != shape + (3, 2) or directions.shape != shape + (2, 2)
            or lower.shape != shape or upper.shape != shape or compliance.shape != shape + (2,)):
        raise ValueError('expected per-face charts, yarn pairs, bounds and two compliances')
    if any(field.dtype != position.dtype for field in fields):
        raise TypeError('face data must match particle precision')
    active = constraint_valid & valid[:, triangles].all(axis=-1)
    if not all(np.isfinite(field[valid]).all() for field in (position, velocity, acceleration, inv_mass)):
        raise ValueError('expected finite particle data')
    if (not all(np.isfinite(field[active]).all() for field in fields)
            or np.any(compliance[active] < 0) or np.any(lower[active] < 0)
            or np.any(lower[active] > upper[active]) or np.any(upper[active] > np.pi)):
        raise ValueError('expected finite data, nonnegative compliance and ordered bounds in [0, pi]')

    charts = np.where(active[..., None, None], material, 0)
    yarns = np.where(active[..., None, None], directions, 0)
    independent = yarns[..., 0, 0] * yarns[..., 1, 1] != yarns[..., 0, 1] * yarns[..., 1, 0]
    coefficients = _fiber_coefficients(charts[..., None, :, :], np.where(independent[..., None, None], yarns, 0))
    low, high = np.where(active, lower, 0), np.where(active, upper, 0)
    weights = np.where(valid, inv_mass, 0)[:, triangles]
    alpha = np.where(active[..., None], compliance, 0) / (dt * dt)
    multiplier = np.zeros_like(compliance)
    projected = prediction.predicted_position.copy()
    for iteration in range(iterations + 1):
        angle, gradient = _weave_gradients(projected[:, triangles], coefficients)
        if iteration == iterations:
            break
        response = np.sum(weights * np.sum(gradient**2, axis=-1), axis=-1)
        old = multiplier[..., 0] - multiplier[..., 1]
        free = angle - response * old
        excess = np.stack((low - free, free - high), axis=-1)
        target = np.divide(np.maximum(excess, 0), response[..., None] + alpha,
                           out=np.zeros_like(multiplier), where=response[..., None] > 0)
        # A face counts whenever it has a response (disabled faces have none), bound or not: a count that
        # depended on the band would jump when an angle sits at a bound.
        count = np.zeros(projected.shape[:-1], projected.dtype)
        solved = (response > 0).astype(projected.dtype)
        np.add.at(count, (slice(None), triangles), np.broadcast_to(solved[..., None], solved.shape + (3,)))
        # The net multiplier moves by the scaled change and splits back into its lower and upper sides, so at
        # most one side stays positive.
        delta = (target[..., 0] - target[..., 1] - old) * pbd_row_scale(count[:, triangles], projected.dtype)
        net = old + delta
        multiplier = np.stack((np.where(net > 0, net, 0), np.where(net < 0, -net, 0)), axis=-1)
        total = np.zeros_like(projected)
        np.add.at(total, (slice(None), triangles), (weights * delta[..., None])[..., None] * gradient)
        np.add(projected, total, out=projected, where=total != 0)
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return WeaveLockStep(prediction.predicted_position, projected, recovered, multiplier, angle)
