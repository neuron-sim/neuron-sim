"""Progressive closure of compliant material stitches on reference curves."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.chains.pbd_curve_stitch.reference import pbd_curve_stitch
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery
from neuron_sim.pbd.chains.pbd_zip_front.static import ZipHistory as ZipHistory


class ZipFront(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    anchor: np.ndarray
    response: np.ndarray
    no_response: np.ndarray
    migrated: np.ndarray
    history: ZipHistory


def _migrate(previous, reverse, geometry, closure):
    initial = np.zeros_like(geometry.multiplier)
    if previous is None:
        return initial
    for old, new in ((previous.endpoints, geometry.endpoints), (previous.weights, geometry.weights),
                     (previous.closure, closure), (previous.multiplier, initial)):
        if old.shape != new.shape or old.dtype != new.dtype:
            raise ValueError('incompatible zip history')
    if previous.reverse != reverse:
        return initial
    keep = ~geometry.no_response & (previous.closure > 0)
    keep &= (previous.endpoints == geometry.endpoints).all(axis=(-2, -1))
    keep &= (previous.weights == geometry.weights).all(axis=(-2, -1))
    retained = np.minimum(1, closure[keep] / previous.closure[keep])
    initial[keep] = retained[:, None] * previous.multiplier[keep]
    return initial


def pbd_zip_front(timestep, position, velocity, acceleration, inv_mass, reference_position,
                  curve_a, curve_b, bounds, front, compliance, valid, constraint_valid,
                  iterations, reverse=False, previous=None) -> ZipFront:
    """Advance a zipper with shared (C+1,) material bounds and (E,) front.

    Each interval has a fixed midpoint stitch, sampled at s on A and at s
    or 1-s on B. Its covered fraction relaxes each XPBD update. Decrease
    front to reopen. Pass the last history for the same environment/slot
    layout: retain only matching ordered anchors, scaling down on retreat.
    Open, disabled and invalid stitches have zero geometry and history.
    Particle and compliance inputs follow pbd_curve_stitch.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dtype = position.dtype
    if bounds.dtype != dtype or front.dtype != dtype or constraint_valid.dtype != np.bool_:
        raise TypeError('expected particle precision and boolean stitch validity')
    if (constraint_valid.ndim != 2 or constraint_valid.shape[0] != len(position)
            or bounds.shape != (constraint_valid.shape[1] + 1,) or front.shape != (len(position),)):
        raise ValueError('expected (E, C) validity, (C+1,) bounds and (E,) front')
    widths = np.diff(bounds)
    if bounds[0] != 0 or (widths.size and bounds[-1] != 1) or not np.all(widths > 0):
        raise ValueError('expected strictly increasing bounds partitioning [0, 1]')
    if not np.all((front >= 0) & (front <= 1)):
        raise ValueError('expected normalized front')
    closure = np.clip((front[:, None] - bounds[:-1]) / widths, 0, 1)
    coordinate = np.broadcast_to(bounds[:-1] + widths / 2, closure.shape)
    geometry = pbd_curve_stitch(timestep, position, velocity, acceleration, inv_mass, reference_position,
                                curve_a, curve_b, coordinate, compliance, valid,
                                constraint_valid & (closure > 0), 0, reverse)
    closure[~geometry.weights.any(axis=(-2, -1))] = 0
    migrated = _migrate(previous, reverse, geometry, closure)
    multiplier = migrated.copy()
    projected = geometry.position
    nodes = geometry.endpoints.reshape(*closure.shape, 4)
    gradient = geometry.weights.reshape(*closure.shape, 4).copy()
    gradient[..., 2:] *= -1
    for slot in range(1, 4):
        for earlier in range(slot):
            shared = nodes[..., earlier] == nodes[..., slot]
            gradient[..., earlier][shared] += gradient[..., slot][shared]
            gradient[..., slot][shared] = 0

    dt = np.asarray(timestep, dtype=dtype)
    for _ in range(iterations):
        for row in range(closure.shape[1]):
            env = np.flatnonzero(~geometry.no_response[:, row])
            indices = nodes[env, row]
            batch = env[:, None]
            coeff = gradient[env, row]
            gap = (coeff[..., None] * projected[batch, indices]).sum(axis=1)
            alpha = compliance[env, row, None] / (dt * dt)
            residual = gap + alpha * multiplier[env, row]
            change = -closure[env, row, None] * residual / (geometry.response[env, row, None] + alpha)
            multiplier[env, row] += change
            mobility = inv_mass[batch, indices] * coeff
            moving, ends = np.nonzero(mobility)
            projected[env[moving], indices[moving, ends]] += mobility[moving, ends, None] * change[moving]

    points = projected[np.arange(len(position))[:, None, None, None], geometry.endpoints]
    anchor = (geometry.weights[..., None] * points).sum(axis=3)
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    history = ZipHistory(reverse, geometry.endpoints, geometry.weights, closure, multiplier)
    return ZipFront(geometry.predicted_position, projected, recovered, anchor, geometry.response,
                    geometry.no_response, migrated, history)
