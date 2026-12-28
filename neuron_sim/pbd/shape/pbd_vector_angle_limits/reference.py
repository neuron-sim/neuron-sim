"""Unilateral XPBD limits on the angle between two directed particle pairs."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class VectorAngleLimits(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    angle: np.ndarray
    violation: np.ndarray
    solvable: np.ndarray


def _angle_gradients(points):
    """Return unsigned radians and four derivatives, zero at singularities."""
    start, end, origin, tip = np.moveaxis(points, -2, 0)
    first, second = end - start, tip - origin
    normal = np.cross(first, second)
    sine = np.hypot.reduce(normal, axis=-1)
    angle = np.arctan2(sine, np.sum(first * second, axis=-1))
    regular = sine > 0
    axis = normal / np.where(regular, sine, 1)[..., None]
    left = np.cross(first, axis) / np.where(regular, np.sum(first * first, axis=-1), 1)[..., None]
    right = np.cross(axis, second) / np.where(regular, np.sum(second * second, axis=-1), 1)[..., None]
    return angle, np.stack((-left, left, -right, right), axis=-2)


def pbd_vector_angle_limits(timestep, position, velocity, acceleration, inv_mass, lower, upper, compliance,
                            endpoints, valid, constraint_valid, iterations) -> VectorAngleLimits:
    """Project shared (C,4) pairs AB, CD in simultaneous rounds after prediction.

    Bounds in radians, compliance and constraint masks are (E,C). Acceleration
    is mass-scaled. Each round scales a row's multiplier change toward either
    bound by the reciprocal of the largest number of rows with a response,
    binding or not, at any of its particles (a row counts once per distinct
    particle), clamps the multiplier's sign, then moves the particles by the
    change made: a plain sum over-shoots by up to a particle's row count, a
    divergent iteration on a mesh, while the scaled change keeps multiplier and
    motion consistent, so a compliant row settles at its compliance. The
    signed multiplier starts at zero per step (positive lower, negative upper).
    Final violation is angle minus its clipped value.
    Disabled rows report zeros. Zero-length pairs report angle zero; collinear
    pairs retain their angle. Neither singularity responds to projection.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if not np.isfinite(inv_mass[valid]).all():
        raise ValueError('expected finite inverse masses')
    if (endpoints.ndim != 2 or endpoints.shape[1] != 4 or endpoints.dtype.kind not in 'iu'
            or np.any(endpoints < 0) or np.any(endpoints >= position.shape[1])):
        raise ValueError('expected four in-range particle indices per constraint')
    shape = (len(position), len(endpoints))
    if any(field.shape != shape for field in (lower, upper, compliance, constraint_valid)):
        raise ValueError('expected per-environment constraint arrays')
    if constraint_valid.dtype != bool or any(field.dtype != position.dtype for field in (lower, upper, compliance)):
        raise TypeError('expected boolean mask and parameters matching particle precision')
    active = np.nonzero(constraint_valid & valid[:, endpoints].all(axis=-1))
    low, high, soft = lower[active], upper[active], compliance[active]
    if not np.all((0 <= low) & (low <= high) & (high <= np.pi) & np.isfinite(soft) & (soft >= 0)):
        raise ValueError('expected ordered bounds in [0, pi] and finite nonnegative compliance')

    nodes = endpoints[active[1]]
    index = active[0][:, None], nodes
    weights = inv_mass[index]
    shared = [(left, right, nodes[:, left] == nodes[:, right]) for left in (0, 1) for right in (2, 3)]
    # A row moves each of its distinct particles once: a slot that repeats an earlier one does not count.
    distinct = np.ones(nodes.shape, bool)
    for _, right, same in shared:
        distinct[:, right] &= ~same
    alpha = soft / (dt * dt)
    projected = prediction.predicted_position.copy()
    multiplier = np.zeros(shape, position.dtype)
    for iteration in range(iterations + 1):
        angle, gradient = _angle_gradients(projected[index])
        for left, right, same in shared:
            gradient[same, left] += gradient[same, right]
            gradient[same, right] = 0
        response = np.sum(weights * np.sum(gradient**2, axis=-1), axis=-1)
        if iteration == iterations:
            break
        old = multiplier[active]
        free = angle - response * old
        count = np.zeros(projected.shape[:-1], projected.dtype)
        np.add.at(count, index, (response > 0)[:, None] & distinct)
        scale = pbd_row_scale(count[index], old.dtype)
        trials = []
        for bound in (low, high):
            trial = np.zeros_like(old)
            np.divide(bound - free, response + alpha, out=trial, where=response > 0)
            trials.append(old + scale * (trial - old))
        updated = np.where(response > 0, np.maximum(trials[0], 0) + np.minimum(trials[1], 0), 0)
        change = updated - old
        multiplier[active] = updated
        correction = (weights * change[:, None])[..., None] * gradient
        total = np.zeros_like(projected)
        np.add.at(total, index, correction)
        np.add(projected, total, out=projected, where=total != 0)

    angles = np.zeros_like(multiplier)
    violation = np.zeros_like(multiplier)
    solvable = np.zeros(shape, bool)
    angles[active] = angle
    violation[active] = angle - np.clip(angle, low, high)
    solvable[active] = response > 0
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return VectorAngleLimits(prediction.predicted_position, projected, recovered, multiplier,
                             angles, violation, solvable)
