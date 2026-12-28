"""Batched Jacobi step for signed tetrahedral volume constraints."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery
from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_volume.reference import pbd_volume


class VolumeStep(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    residual: np.ndarray
    valid: np.ndarray


def pbd_volume_step(timestep, position, velocity, acceleration, inv_mass, endpoints,
                    rest_volume, strength, valid, iterations) -> VolumeStep:
    """Advance (E, P, 3) nodes with (E, P) inverse masses and shared (C, 4) indices.

    Acceleration is per node, already mass-scaled. Rest volume, strength and
    participation are (E, C). Each round scales an element's strength by the
    reciprocal of the largest number of participating elements with a response
    (positive weighted gradient norm) at any of its nodes, whatever their error,
    then moves the nodes simultaneously by the sum of the scaled corrections in
    element order: a plain sum over-shoots by up to a node's element count, a
    divergent iteration on a tetrahedral mesh, while one scale per element keeps
    its momentum balance. Even at zero rounds,
    report final signed volume minus rest volume for every element and final
    solvability (participating with positive weighted gradient norm).
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if endpoints.ndim != 2 or endpoints.shape[1] != 4 or endpoints.dtype.kind not in 'iu':
        raise ValueError('expected integer tetrahedron indices')
    particles = np.ones_like(inv_mass, dtype=bool)
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), particles)
    if np.any(endpoints < 0) or np.any(endpoints >= position.shape[1]):
        raise ValueError('particle index out of range')
    shape = (position.shape[0], len(endpoints))
    if rest_volume.shape != shape or strength.shape != shape or valid.shape != shape or valid.dtype != np.bool_:
        raise ValueError('expected per-element rest volume, strength and boolean participation')
    if rest_volume.dtype != position.dtype or strength.dtype != position.dtype:
        raise TypeError('volume and strength must match particle precision')

    projected = prediction.predicted_position
    for _ in range(iterations):
        *_, solved = pbd_volume(endpoints, projected, inv_mass, rest_volume, strength, valid)
        count = np.zeros(projected.shape[:-1], projected.dtype)
        np.add.at(count, (slice(None), endpoints), np.broadcast_to(solved[..., None], solved.shape + (4,)))
        scaled = strength * pbd_row_scale(count[:, endpoints], strength.dtype)
        *corners, _, _ = pbd_volume(endpoints, projected, inv_mass, rest_volume, scaled, valid)
        total = np.zeros_like(projected)
        np.add.at(total, (slice(None), endpoints), np.stack(corners, axis=2))
        projected += total

    *_, volume, solvable = pbd_volume(endpoints, projected, inv_mass, rest_volume, strength, valid)
    recovered = pbd_velocity_recovery(dt, prediction.original_position, projected, inv_mass, particles)
    return VolumeStep(projected, recovered, volume - rest_volume, solvable)
