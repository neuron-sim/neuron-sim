"""Signed bending constraints on pairs of oriented triangles."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class DihedralStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


def _dot(left, right):
    return np.sum(left * right, axis=-1)


def _dihedral_gradients(points):
    """Angle from face ABC to BAD about AB, and derivatives in A,B,C,D order."""
    start, end, left, right = np.moveaxis(points, -2, 0)
    edge = end - start
    arms = np.stack((left - start, right - start), axis=-2)
    first = np.cross(edge, left - start)
    second = np.cross(right - start, edge)
    normals = np.stack((first, second), axis=-2)
    area_sq = _dot(normals, normals)
    length_sq = _dot(edge, edge)
    active = (length_sq > 0) & (area_sq > 0).all(axis=-1)
    length_sq = np.where(active, length_sq, 1)
    length = np.sqrt(length_sq)
    sine = _dot(np.cross(first, second), edge) / length
    angle = np.arctan2(sine, _dot(first, second))

    factor = np.zeros_like(area_sq)
    np.divide(-length[..., None], area_sq, out=factor, where=active[..., None])
    tips = factor[..., None] * normals
    fraction = _dot(arms, edge[..., None, :]) / length_sq[..., None]
    grad_start = np.sum((fraction - 1)[..., None] * tips, axis=-2)
    grad_end = -np.sum(fraction[..., None] * tips, axis=-2)
    gradients = np.concatenate((grad_start[..., None, :], grad_end[..., None, :], tips), axis=-2)
    return np.where(active, angle, 0), gradients, active


def _dihedral_corrections(points, weights, target):
    angle, gradients, active = _dihedral_gradients(points)
    error = np.fmod(angle - target, 2 * np.pi)
    error = np.where(error >= np.pi, error - 2 * np.pi, error)
    error = np.where(error < -np.pi, error + 2 * np.pi, error)
    error = np.where(active, error, 0)
    response = np.sum(weights * _dot(gradients, gradients), axis=-1)
    scale = np.zeros_like(error)
    np.divide(-error, response, out=scale, where=response > 0)
    return error, (scale[..., None] * weights)[..., None] * gradients, active & (response > 0)


def pbd_dihedral(timestep, position, velocity, acceleration, inv_mass, rest_angle,
                 hinges, valid, constraint_valid, iterations) -> DihedralStep:
    """Predict, project simultaneous hinges, then recover velocity from total displacement.

    Particle vectors are (E,P,3), inverse masses and validity (E,P). Acceleration
    is already mass-scaled. Each shared (H,4) row A,B,C,D joins ABC and BAD;
    flat is zero, positive follows the right hand about AB. Targets in radians
    and hinge masks are (E,H). Errors wrap to [-pi,pi). Invalid, degenerate
    and zero-response hinges contribute nothing. Each Jacobi round sums the
    corrections of a node and multiplies the sum by the reciprocal of the number
    of solved hinges at the node: a plain sum over-shoots by up to a node's hinge
    count, a divergent iteration on a mesh.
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
    if rest_angle.shape != shape or constraint_valid.shape != shape or constraint_valid.dtype != np.bool_:
        raise ValueError('expected per-hinge angles and boolean validity')
    if rest_angle.dtype != position.dtype:
        raise TypeError('rest angles must match particle precision')
    env, slot = np.nonzero(constraint_valid & valid[:, hinges].all(axis=-1))
    target = rest_angle[env, slot]
    if not np.isfinite(target).all():
        raise ValueError('active rest angles must be finite')
    nodes = env[:, None], hinges[slot]
    weights = inv_mass[nodes]
    projected = prediction.predicted_position.copy()
    for _ in range(iterations):
        _, corrections, solved = _dihedral_corrections(projected[nodes], weights, target)
        total = np.zeros_like(projected)
        np.add.at(total, nodes, corrections)
        count = np.zeros(projected.shape[:-1], projected.dtype)
        np.add.at(count, nodes, np.broadcast_to(solved[:, None], corrections.shape[:-1]))
        total *= np.reciprocal(np.maximum(count, 1))[..., None]
        np.add(projected, total, out=projected, where=total != 0)
    recovered = pbd_velocity_recovery(dt, prediction.original_position, projected, inv_mass, valid)
    return DihedralStep(prediction.predicted_position, projected, recovered)
