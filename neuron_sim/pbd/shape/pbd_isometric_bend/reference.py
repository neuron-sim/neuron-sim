"""Isometric bending with a fixed reference cotangent stencil per hinge."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm
from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class IsometricBendStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    rest_energy: np.ndarray


def _bend_stencil(reference):
    """Factor Q = scale * K K^T, with scale = 3 / (area_ABC + area_BAD)."""
    start, end = reference[..., :1, :], reference[..., 1:2, :]
    tips = reference[..., 2:, :]
    edge = end - start
    twice_area = norm(np.cross(edge, tips - start))
    usable = (twice_area > 0).all(axis=-1)
    inverse = np.zeros_like(twice_area)
    np.divide(1, twice_area, out=inverse, where=usable[..., None])
    cot_start = np.sum(edge * (tips - start), axis=-1) * inverse
    cot_end = np.sum(edge * (end - tips), axis=-1) * inverse
    endpoints = -np.stack((cot_end.sum(axis=-1), cot_start.sum(axis=-1)), axis=-1)
    stencil = np.concatenate((endpoints, cot_start + cot_end), axis=-1)
    scale = np.zeros_like(usable, dtype=reference.dtype)
    np.divide(6, twice_area.sum(axis=-1), out=scale, where=usable)
    return stencil, scale


def _bend_energy_gradients(points, stencil, scale):
    """Evaluate half the quadratic form and Q times the current coordinates."""
    relative = points[..., 1:, :] - points[..., :1, :]
    curvature = np.sum(stencil[..., 1:, None] * relative, axis=-2)
    energy = scale * np.sum(curvature**2, axis=-1) / 2
    gradients = (scale[..., None] * stencil)[..., None] * curvature[..., None, :]
    return energy, gradients


def pbd_isometric_bend(timestep, position, velocity, acceleration, inv_mass, rest_position,
                       compliance, hinges, valid, constraint_valid, iterations) -> IsometricBendStep:
    """Project energy minus rest energy with simultaneous XPBD updates.

    Current and rest vectors are (E,P,3); acceleration is mass-scaled. Rows
    A,B,C,D of (H,4) join ABC and BAD. Compliance and enable bits are (E,H).
    Either zero reference area disables the hinge, not a zero current area.
    Fixed nodes enter the energy but never move. Zero response leaves the
    multiplier unchanged; multipliers start at zero on each call. Each round
    scales a hinge's multiplier change by the reciprocal of the largest number
    of solved hinges at any of its nodes, then updates the multiplier and moves
    the nodes by that same change: a plain sum over-shoots by up to a node's
    hinge count, a divergent iteration on a mesh, while the scaled change keeps
    multiplier and motion consistent, so a compliant hinge settles at its
    compliance.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if hinges.ndim != 2 or hinges.shape[1] != 4 or hinges.dtype.kind not in 'iu':
        raise ValueError('expected integer hinge quadruples')
    if np.any(hinges < 0) or np.any(hinges >= position.shape[1]):
        raise ValueError('particle index out of range')
    shape = (len(position), len(hinges))
    if constraint_valid.shape != shape or constraint_valid.dtype != np.bool_:
        raise ValueError('expected per-hinge boolean validity')
    if rest_position.shape != position.shape or compliance.shape != shape:
        raise ValueError('expected per-node rest positions and per-hinge compliance')
    if rest_position.dtype != position.dtype or compliance.dtype != position.dtype:
        raise TypeError('rest positions and compliance must match particle precision')
    active = constraint_valid & valid[:, hinges].all(axis=-1)
    reference = np.where(active[..., None, None], rest_position[:, hinges], 0)
    if (not np.isfinite(reference).all() or not np.isfinite(compliance[active]).all()
            or np.any(compliance[active] < 0)):
        raise ValueError('active hinges require finite data and nonnegative compliance')

    stencil, scale = _bend_stencil(reference)
    rest_energy, _ = _bend_energy_gradients(reference, stencil, scale)
    alpha = np.where(active, compliance, 0) / (dt * dt)
    weights = np.where(valid, inv_mass, 0)[:, hinges]
    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(compliance)
    for _ in range(iterations):
        energy, gradients = _bend_energy_gradients(projected[:, hinges], stencil, scale)
        response = np.sum(weights * np.sum(gradients**2, axis=-1), axis=-1)
        delta = np.zeros_like(multiplier)
        np.divide(rest_energy - energy - alpha * multiplier, response + alpha, out=delta, where=response > 0)
        count = np.zeros(projected.shape[:-1], projected.dtype)
        np.add.at(count, (slice(None), hinges), np.broadcast_to((response > 0)[..., None], weights.shape))
        delta *= pbd_row_scale(count[:, hinges], delta.dtype)
        multiplier += delta
        change = np.zeros_like(projected)
        np.add.at(change, (slice(None), hinges), (delta[..., None] * weights)[..., None] * gradients)
        np.add(projected, change, out=projected, where=change != 0)
    recovered = pbd_velocity_recovery(dt, prediction.original_position, projected, inv_mass, valid)
    return IsometricBendStep(prediction.predicted_position, projected, recovered, multiplier, rest_energy)
