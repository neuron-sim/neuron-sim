"""Batched distance topology rebuild and warm-started compliant projection."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery
from neuron_sim.pbd.scheduling.pbd_dynamic_topology.static import EdgeHistory as EdgeHistory


class DynamicTopologyStep(NamedTuple):
    count: np.ndarray
    source_slot: np.ndarray
    node_offsets: np.ndarray
    incident_edges: np.ndarray
    migrated: np.ndarray
    history: EdgeHistory
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


def _check_ids(ids, enabled):
    if ids.dtype.kind != 'i' or np.any(ids[enabled] < 0):
        raise ValueError('expected nonnegative signed integer edge IDs')
    ordered = np.sort(np.where(enabled, ids, -1), axis=1)
    if np.any((ordered[:, 1:] >= 0) & (ordered[:, 1:] == ordered[:, :-1])):
        raise ValueError('duplicate edge ID in environment')


def _migrate(previous, ids, pairs, dtype):
    initial = np.zeros(ids.shape, dtype=dtype)
    if previous is None:
        return initial
    old_ids, old_pairs, old_values = previous
    if (old_ids.ndim != 2 or len(old_ids) != len(ids) or old_pairs.shape != old_ids.shape + (2,)
            or old_pairs.dtype.kind not in 'iu' or old_values.shape != old_ids.shape or old_values.dtype != dtype):
        raise ValueError('incompatible edge history')
    _check_ids(old_ids, old_ids != -1)
    old_env, old_edge = np.nonzero(old_ids >= 0)
    new_env, new_edge = np.nonzero(ids >= 0)
    env = np.concatenate((old_env, new_env))
    keys = np.concatenate((old_ids[old_env, old_edge], ids[new_env, new_edge]))
    order = np.lexsort((keys, env))
    before, after = order[:-1], order[1:]
    match = (env[before] == env[after]) & (keys[before] == keys[after])
    old = before[match]
    new = after[match] - len(old_env)
    batch, src, dst = old_env[old], old_edge[old], new_edge[new]
    same = (old_pairs[batch, src] == pairs[batch, dst]).all(axis=1)
    initial[batch[same], dst[same]] = old_values[batch[same], src[same]]
    return initial


def _adjacency(pairs, node_count):
    nenv, capacity, _ = pairs.shape
    nodes = pairs.reshape(nenv, 2 * capacity)
    offsets = np.zeros((nenv, node_count + 1), dtype=np.intp)
    env, index = np.nonzero(nodes >= 0)
    np.add.at(offsets, (env, nodes[env, index] + 1), 1)
    np.cumsum(offsets, axis=1, out=offsets)
    order = np.argsort(np.where(nodes >= 0, nodes, node_count), axis=1, kind='stable')
    incident = np.where(np.arange(2 * capacity) < offsets[:, -1:], order // 2, -1)
    return offsets, incident


def pbd_dynamic_topology(timestep, position, velocity, acceleration, inv_mass, rest_length, compliance,
                         endpoints, edge_id, valid, constraint_valid, iterations, previous=None) -> DynamicTopologyStep:
    """Replace the live slots for one frame and advance (E, P, 3) particles.

    Slots (E, C) have unique nonnegative IDs per environment and ordered
    endpoints (E, C, 2). Disable a slot to delete it. Only enabled edges
    with valid particles survive, in slot order. Pass the last result's
    history to retain multipliers across moves, not deletions or rewires.
    Indices and IDs pad with -1, multipliers with zero. Node offsets delimit
    incident compact edge indices, one entry per endpoint.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    shape = edge_id.shape
    if (len(shape) != 2 or shape[0] != len(position) or endpoints.shape != shape + (2,)
            or endpoints.dtype.kind not in 'iu' or constraint_valid.dtype != np.bool_
            or any(array.shape != shape for array in (rest_length, compliance, constraint_valid))):
        raise ValueError('expected (E, C) edge arrays, boolean mask and (E, C, 2) integer endpoints')
    if rest_length.dtype != dtype or compliance.dtype != dtype:
        raise TypeError('edge parameters must match particle precision')
    _check_ids(edge_id, constraint_valid)
    env, slot = np.nonzero(constraint_valid)
    active_pairs = endpoints[env, slot]
    if np.any(active_pairs < 0) or np.any(active_pairs >= valid.shape[1]):
        raise ValueError('particle index out of range')
    keep = valid[env[:, None], active_pairs].all(axis=1)
    env, slot = env[keep], slot[keep]
    count = np.bincount(env, minlength=len(position))
    edge = np.arange(len(env)) - (count.cumsum() - count)[env]
    source = np.full(shape, -1, dtype=np.intp)
    ids = np.full_like(edge_id, -1)
    pairs = np.full(endpoints.shape, -1, dtype=np.intp)
    source[env, edge] = slot
    ids[env, edge] = edge_id[env, slot]
    pairs[env, edge] = active_pairs[keep]
    offsets, incident = _adjacency(pairs, valid.shape[1])
    migrated = _migrate(previous, ids, pairs, dtype)
    multiplier = migrated.copy()
    rest = np.zeros_like(rest_length)
    alpha = np.zeros_like(compliance)
    for values in (rest_length[env, slot], compliance[env, slot]):
        if not np.all(np.isfinite(values) & (values >= 0)):
            raise ValueError('active rest lengths and compliance must be finite and nonnegative')
    rest[env, edge] = rest_length[env, slot]
    alpha[env, edge] = compliance[env, slot] / (dt * dt)

    projected = prediction.predicted_position.copy()
    for _ in range(iterations):
        for index in range(count.max(initial=0)):
            batch = np.flatnonzero(count > index)
            left, right = pairs[batch, index].T
            delta = projected[batch, left] - projected[batch, right]
            length = np.hypot.reduce(delta, axis=1)
            weight = inv_mass[batch, left] + inv_mass[batch, right]
            solve = (length > 0) & (weight > 0)
            batch, left, right = batch[solve], left[solve], right[solve]
            scaled = alpha[batch, index]
            residual = length[solve] - rest[batch, index] + scaled * multiplier[batch, index]
            change = -residual / (weight[solve] + scaled)
            multiplier[batch, index] += change
            correction = change[:, None] * (delta[solve] / length[solve, None])
            for nodes, displacement in ((left, correction), (right, -correction)):
                moving = inv_mass[batch, nodes] > 0
                rows, cols = batch[moving], nodes[moving]
                projected[rows, cols] += inv_mass[rows, cols, None] * displacement[moving]
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return DynamicTopologyStep(count, source, offsets, incident, migrated, EdgeHistory(ids, pairs, multiplier),
                               prediction.predicted_position, projected, recovered)
