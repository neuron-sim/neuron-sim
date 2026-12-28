"""Base-step XPBD with independently clocked distance and signed-volume groups."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class RateGroup(NamedTuple):
    endpoints: np.ndarray
    rest: np.ndarray
    compliance: np.ndarray
    constraint_id: np.ndarray
    valid: np.ndarray
    period: int = 1
    phase: int = 0
    enabled: bool = True
    reset: bool = False


class RateHistory(NamedTuple):
    tick: int
    elapsed: np.floating
    endpoints: np.ndarray
    constraint_id: np.ndarray
    rest: np.ndarray
    scale: np.ndarray
    multiplier: np.ndarray


class MultirateStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    active: np.ndarray
    history: tuple[RateHistory, ...]


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _live_ids(group, valid, dtype):
    nodes = group.endpoints
    if (nodes.ndim != 2 or nodes.shape[1] not in (2, 4) or nodes.dtype.kind not in 'iu'
            or np.any(nodes < 0) or np.any(nodes >= valid.shape[1])
            or np.any(np.diff(np.sort(nodes, axis=1), axis=1) == 0)):
        raise ValueError('expected distinct in-range pairs or tetrahedra')
    shape = (len(valid), len(nodes))
    if (any(field.shape != shape for field in (group.rest, group.compliance, group.constraint_id, group.valid))
            or group.constraint_id.dtype.kind != 'i' or group.valid.dtype != np.bool_):
        raise ValueError('expected (E,C) parameters, signed IDs and boolean mask')
    if group.rest.dtype != dtype or group.compliance.dtype != dtype:
        raise TypeError('group parameters must match particle precision')
    live = group.valid & valid[:, nodes].all(axis=-1) & group.enabled
    rest, compliance = group.rest[live], group.compliance[live]
    if (not np.isfinite(rest).all() or (nodes.shape[1] == 2 and np.any(rest < 0))
            or not np.isfinite(compliance).all() or np.any(compliance < 0)):
        raise ValueError('invalid reference or compliance')
    if np.any(group.constraint_id[live] < 0):
        raise ValueError('negative live constraint ID')
    ids = np.where(live, group.constraint_id, -1)
    ordered = np.sort(ids, axis=1)
    if np.any((ordered[:, 1:] >= 0) & (ordered[:, 1:] == ordered[:, :-1])):
        raise ValueError('duplicate live constraint ID')
    return ids


def _inherit(group, ids, previous):
    multiplier = np.zeros_like(group.rest)
    scale = np.zeros_like(group.rest)
    if previous is None or previous.endpoints.shape[1] != group.endpoints.shape[1]:
        return multiplier, scale
    if len(previous.constraint_id) != len(ids) or previous.multiplier.dtype != multiplier.dtype:
        raise ValueError('history requires stable environments and precision')
    for env, row in enumerate(ids):
        slots = {key: slot for slot, key in enumerate(previous.constraint_id[env]) if key >= 0}
        for slot in np.flatnonzero(row >= 0):
            old = slots.get(row[slot])
            if (old is not None and group.rest[env, slot] == previous.rest[env, old]
                    and np.array_equal(group.endpoints[slot], previous.endpoints[old])
                    and (group.compliance[env, slot] > 0) == (previous.scale[env, old] > 0)):
                multiplier[env, slot] = previous.multiplier[env, old]
                scale[env, slot] = previous.scale[env, old]
    return multiplier, scale


def _geometry(points):
    origin, second, *others = points.swapaxes(0, 1)
    edge = second - origin
    if not others:
        length = np.hypot.reduce(edge, axis=1)
        direction = np.divide(edge, length[:, None], out=np.zeros_like(edge), where=length[:, None] > 0)
        return length, np.stack((-direction, direction), axis=1)
    side, last = (point - origin for point in others)
    normal = np.cross(side, last)
    volume = np.sum(edge * normal, axis=1) / 6
    gradients = np.stack((normal, np.cross(last, edge), np.cross(edge, side)), axis=1) / 6
    return volume, np.concatenate((-gradients.sum(axis=1, keepdims=True), gradients), axis=1)


def _project(group, ids, position, inv_mass, interval, iterations, multiplier, scale):
    env, slot = np.nonzero(ids >= 0)
    nodes = group.endpoints[slot]
    rows = env[:, None]
    weights = inv_mass[rows, nodes]
    compliance = group.compliance[env, slot]
    alpha = compliance / (interval * interval)
    new_scale = np.where(compliance > 0, alpha, -1 / (interval * interval))
    multiplier[env, slot] *= scale[env, slot] / new_scale
    scale[env, slot] = new_scale
    for _ in range(iterations):
        value, gradients = _geometry(position[rows, nodes])
        denominator = np.sum(weights * np.sum(gradients * gradients, axis=-1), axis=1)
        residual = value - group.rest[env, slot] + alpha * multiplier[env, slot]
        change = np.divide(-residual, denominator + alpha, out=np.zeros_like(value), where=denominator > 0)
        count = np.zeros(position.shape[:-1], position.dtype)
        np.add.at(count, (rows, nodes), np.broadcast_to((denominator > 0)[:, None], nodes.shape))
        change *= pbd_row_scale(count[rows, nodes], change.dtype)
        multiplier[env, slot] += change
        correction = (change[:, None] * weights)[..., None] * gradients
        total = np.zeros_like(position)
        np.add.at(total, (rows, nodes), correction)
        position += total


def pbd_multirate(timestep, position, velocity, acceleration, inv_mass, valid, groups, iterations,
                  previous=None) -> MultirateStep:
    """Advance one base step. Pass the last history in stable group order.

    Each group has shared (C,2) or (C,4) topology and (E,C) slot fields.
    Enabled ticks start at zero. A reset or disable drops that group's clock
    and bindings. On tick % period == phase, project for all Jacobi rounds
    before the next group reads positions. In each round a row's multiplier
    change is scaled by the reciprocal of the largest number of solved rows
    (positive weighted gradient norm, whatever their error) at any of its
    nodes, then updates the multiplier and moves the nodes by the sum: a plain
    sum over-shoots by up to a node's row count, a divergent iteration on a
    mesh, while one scale per row keeps multiplier and motion consistent, so
    compliance keeps its meaning. The first interval includes all
    steps since startup; later intervals sum actual steps since the last event.
    History scale is compliance / interval², or -1 / interval² for rigid slots.
    """
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0 or not _integer(iterations) or iterations < 0:
        raise ValueError('expected positive finite timestep and nonnegative integer iterations')
    if previous is not None and len(previous) != len(groups):
        raise ValueError('expected one history per group')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    projected = prediction.predicted_position.copy()
    active = np.zeros(len(groups), dtype=bool)
    history = []
    for index, group in enumerate(groups):
        if (not _integer(group.period) or not _integer(group.phase) or not 0 <= group.phase < group.period
                or not all(isinstance(flag, (bool, np.bool_)) for flag in (group.enabled, group.reset))):
            raise ValueError('expected integer 0 <= phase < period and boolean controls')
        ids = _live_ids(group, valid, position.dtype)
        old = None if previous is None or group.reset or not group.enabled else previous[index]
        tick = 0 if old is None else old.tick
        elapsed = dt[()] if old is None else old.elapsed + dt[()]
        multiplier, scale = _inherit(group, ids, old)
        active[index] = group.enabled and tick % group.period == group.phase
        if active[index]:
            _project(group, ids, projected, inv_mass, elapsed, iterations, multiplier, scale)
        if active[index] or not group.enabled:
            elapsed = position.dtype.type(0)
        history.append(RateHistory(tick + 1 if group.enabled else 0, elapsed, group.endpoints.copy(),
                                   ids, group.rest.copy(), scale, multiplier))
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return MultirateStep(prediction.predicted_position, projected, recovered, active, tuple(history))
