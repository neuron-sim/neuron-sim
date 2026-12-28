"""One particle prediction, ordered PBD family sweeps and one velocity recovery."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_angle_step.reference import _angle_gradients
from neuron_sim.pbd.core.pbd_distance.reference import pbd_distance
from neuron_sim.pbd.core.pbd_gather_corrections import pbd_gather_corrections, pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery
from neuron_sim.pbd.core.pbd_volume.reference import pbd_volume


class MixedStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


def _active(valid, endpoints, width, enabled, dtype, *parameters):
    if endpoints.ndim != 2 or endpoints.shape[1] != width or endpoints.dtype.kind not in 'iu':
        raise ValueError(f'expected integer endpoints of width {width}')
    if np.any(endpoints < 0) or np.any(endpoints >= valid.shape[1]):
        raise ValueError('particle index out of range')
    shape = (len(valid), len(endpoints))
    if enabled.dtype != np.bool_ or enabled.shape != shape or any(param.shape != shape for param in parameters):
        raise ValueError('expected per-constraint parameters and boolean validity')
    if any(param.dtype != dtype for param in parameters):
        raise TypeError('constraint parameters must match particle precision')
    return enabled & valid[:, endpoints].all(axis=-1)


def pbd_mixed_step(timestep, position, velocity, acceleration, inv_mass, valid,
                   distance_endpoints, rest_length, distance_valid,
                   volume_endpoints, rest_volume, strength, volume_valid,
                   angle_endpoints, rest_cosine, angle_valid, iterations) -> MixedStep:
    """Advance (E, P, 3) particles with already mass-scaled acceleration.

    Each round commits distance, signed volume, then cosine bending (vertex
    second). Within a family, corrections come from a common snapshot; each
    row's step is scaled by the reciprocal of the largest number of solved rows
    of that family at any of its nodes, and nodes move by the sum of the scaled
    corrections: a plain sum over-shoots by up to a node's row count, a
    divergent iteration on a mesh; one scale per row keeps its correction
    momentum-balanced. Shared endpoints have
    widths 2, 4 and 3; each family's parameters and enable bits are (E, C),
    possibly C=0. All indexed particles must be valid to contribute.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    pairs = _active(valid, distance_endpoints, 2, distance_valid, dtype, rest_length)
    cells = _active(valid, volume_endpoints, 4, volume_valid, dtype, rest_volume, strength)
    bends = _active(valid, angle_endpoints, 3, angle_valid, dtype, rest_cosine)
    if not np.all(rest_length[pairs] >= 0):
        raise ValueError('active constraints require nonnegative rest lengths')
    if not np.all(np.abs(rest_cosine[bends]) <= 1):
        raise ValueError('active rest cosines must be in [-1, 1]')
    if not (np.all(np.isfinite(rest_volume[cells])) and np.all(np.isfinite(strength[cells]))):
        raise ValueError('active volume cells require finite rest_volume and strength')

    weights = np.where(valid, inv_mass, 0)
    env, slot = np.nonzero(bends)
    nodes = env[:, None], angle_endpoints[slot]
    bend_weights = weights[nodes]
    bend_movable = (bend_weights > 0)[..., None]
    volume_movable = (weights[:, volume_endpoints] > 0)[..., None]
    target = rest_cosine[bends]
    projected = prediction.predicted_position.copy()
    for _ in range(iterations):
        first, second, solvable = pbd_distance(distance_endpoints, projected, weights, rest_length, pairs)
        count = pbd_gather_corrections(distance_endpoints, weights, first, second, solvable)[1]
        share = pbd_row_scale(count[:, distance_endpoints], dtype)[..., None]
        projected += pbd_gather_corrections(distance_endpoints, weights, first * share, second * share, solvable)[0]

        *corners, _, solvable = pbd_volume(volume_endpoints, projected, weights, rest_volume, strength, cells)
        # Disabled, unsolved and fixed corners add 0 * gradient: leave them out, so a NaN corner moves only
        # the movable nodes of its own solvable tetrahedra (none, since NaN makes a tetrahedron unsolvable).
        count = np.zeros(projected.shape[:-1], dtype)
        np.add.at(count, (slice(None), volume_endpoints), np.broadcast_to(solvable[..., None], solvable.shape + (4,)))
        share = pbd_row_scale(count[:, volume_endpoints], dtype)[..., None, None]
        corners = np.where(solvable[..., None, None] & volume_movable, np.stack(corners, axis=2) * share, 0)
        total = np.zeros_like(projected)
        np.add.at(total, (slice(None), volume_endpoints), corners)
        projected += total

        cosine, gradients, nonzero = _angle_gradients(projected[nodes])
        denominator = np.sum(bend_weights * np.sum(gradients**2, axis=-1), axis=-1)
        scale = np.zeros_like(cosine)
        solved = nonzero & (denominator > 0)
        np.divide(target - cosine, denominator, out=scale, where=solved)
        count = np.zeros(projected.shape[:-1], dtype)
        np.add.at(count, nodes, np.broadcast_to(solved[:, None], solved.shape + (3,)))
        scale *= pbd_row_scale(count[nodes], dtype)
        total.fill(0)
        # Unsolved rows and fixed nodes add nothing: a NaN gradient times a zero scale is NaN and would
        # reach every node of the triple (as the volume sweep above).
        keep = solved[:, None, None] & bend_movable
        np.add.at(total, nodes, np.where(keep, (scale[:, None] * bend_weights)[..., None] * gradients, 0))
        projected += total

    recovered = pbd_velocity_recovery(dt, prediction.original_position, projected, inv_mass, valid)
    return MixedStep(prediction.predicted_position, projected, recovered)
