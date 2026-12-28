"""Batched PBD distance step with simultaneous constraint updates."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_distance.reference import pbd_distance
from neuron_sim.pbd.core.pbd_gather_corrections import pbd_gather_corrections, pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class DistanceStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


def pbd_distance_step(timestep, position, velocity, acceleration, inv_mass, rest_length,
                      endpoints, valid, constraint_valid, iterations) -> DistanceStep:
    """Advance (E, P, 3) particles with shared (C, 2) endpoints and (E, C) rest lengths.

    Acceleration is per particle, already mass-scaled: prediction uses unit
    inverse mass for moving particles only. Projection uses the true weights.
    Both endpoints must be valid (E, P) and the constraint enabled (E, C).
    Each round scales a pair's correction by the reciprocal of the larger
    count of solvable pairs at its movable ends and commits the gathered sum: a
    plain sum over-shoots by up to a particle's pair count, a divergent
    iteration on a tetrahedral mesh; one scale per pair keeps its correction
    momentum-balanced. Zero rounds keep the prediction; recovery always requires
    a finite positive timestep.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected (nenv, nparticle, 3) positions')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if endpoints.ndim != 2 or endpoints.shape[1] != 2 or endpoints.dtype.kind not in 'iu':
        raise ValueError('expected integer endpoint pairs')
    if np.any(endpoints < 0) or np.any(endpoints >= position.shape[1]):
        raise ValueError('particle index out of range')
    shape = (position.shape[0], len(endpoints))
    if rest_length.shape != shape or constraint_valid.shape != shape or constraint_valid.dtype != np.bool_:
        raise ValueError('expected per-constraint rest lengths and boolean validity')
    if rest_length.dtype != position.dtype:
        raise TypeError('rest lengths must match particle precision')

    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    active = constraint_valid & valid[:, endpoints].all(axis=-1)
    if np.any(~(rest_length[active] >= 0)):
        raise ValueError('active constraints require nonnegative rest lengths')
    weights = np.where(valid, inv_mass, 0)
    projected = prediction.predicted_position.copy()
    for _ in range(iterations):
        first, second, solvable = pbd_distance(endpoints, projected, weights, rest_length, active)
        count = pbd_gather_corrections(endpoints, weights, first, second, solvable)[1]
        share = pbd_row_scale(count[:, endpoints], projected.dtype)[..., None]
        projected += pbd_gather_corrections(endpoints, weights, first * share, second * share, solvable)[0]
    recovered = pbd_velocity_recovery(dt, prediction.original_position, projected, inv_mass, valid)
    return DistanceStep(prediction.predicted_position, projected, recovered)
