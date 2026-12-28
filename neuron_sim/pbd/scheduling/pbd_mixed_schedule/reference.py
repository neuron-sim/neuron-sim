"""Batched XPBD with a sequence of synchronous family groups per round."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_angle_step.reference import _angle_gradients
from neuron_sim.pbd.core.pbd_area_step.reference import _area_gradients
from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_mixed_step.reference import _active
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class ScheduleFamily(NamedTuple):
    endpoints: np.ndarray
    rest: np.ndarray
    compliance: np.ndarray
    valid: np.ndarray


class MixedScheduleStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: dict[str, np.ndarray]
    residual: dict[str, np.ndarray]


def _geometry(name, points, rest):
    if name == 'angle':
        cosine, gradient, defined = _angle_gradients(points)
        return np.where(defined, cosine - rest, 0), gradient
    if name == 'area':
        area, gradient = _area_gradients(points)
        return area - rest, gradient
    edge = points[:, 0] - points[:, 1]
    length = np.hypot.reduce(edge, axis=-1, keepdims=True)
    unit = np.divide(edge, length, out=np.zeros_like(edge), where=length > 0)
    return length[:, 0] - rest, np.stack((unit, -unit), axis=1)


def pbd_mixed_schedule(timestep, position, velocity, acceleration, inv_mass, valid,
                       distance: ScheduleFamily, angle: ScheduleFamily, area: ScheduleFamily,
                       schedule) -> MixedScheduleStep:
    """Predict once, project, then recover velocity from the original positions.

    Particle vectors are (E,P,3), acceleration already mass-scaled. Each family
    has shared (C,2/3/3) indices and (E,C) targets, compliance and enable bits.
    Targets are length, cosine (middle vertex) and unsigned area respectively.
    schedule[round][group] contains distinct family names. Groups commit in
    order; within one group every row is solved from one snapshot, its
    multiplier change is scaled by the reciprocal of the largest number of
    solved rows of the group at any of its movable nodes, the multiplier takes
    the scaled change and the nodes move by the sum of the scaled corrections in
    distance, angle, area then row order. A plain sum over-shoots wherever a
    node has several rows (factor up to its row count), which on a cloth mesh is
    a divergent iteration; scaling the change itself, not each node's sum,
    keeps multiplier and motion consistent, so a compliant row settles at its
    compliance. Empty groups and omitted families are legal.

    Multipliers (E,C) start at zero each step. Residuals (E,round,C) measure
    geometry minus target after all commits, even for fixed constraints. Masked
    rows and undefined cosines report zero. Zero response leaves lambda intact.
    """
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if not np.isfinite(inv_mass[valid]).all():
        raise ValueError('expected finite inverse masses')
    projected = prediction.predicted_position.copy()
    families = dict(distance=distance, angle=angle, area=area)
    rows, multiplier, residual = {}, {}, {}
    for name, family in families.items():
        endpoints, rest, compliance, enabled = family
        active = _active(valid, endpoints, 2 if name == 'distance' else 3, enabled, dtype, rest, compliance)
        target, softness = rest[active], compliance[active]
        legal = np.abs(target) <= 1 if name == 'angle' else target >= 0
        if not np.all(legal & np.isfinite(target) & np.isfinite(softness) & (softness >= 0)):
            raise ValueError('invalid active target or compliance')
        env, slot = np.nonzero(active)
        nodes = env[:, None], endpoints[slot]
        rows[name] = nodes, inv_mass[nodes], target, softness / (dt * dt), (env, slot)
        multiplier[name] = np.zeros_like(rest)
        residual[name] = np.zeros((len(position), len(schedule), len(endpoints)), dtype=dtype)

    total = np.zeros_like(projected)
    count = np.zeros(projected.shape[:-1], dtype=dtype)
    for sweep, groups in enumerate(schedule):
        for group in groups:
            members = set(group)
            if len(members) != len(group) or not members.issubset(families):
                raise ValueError('expected distinct distance, angle or area names per group')
            if not members:
                continue
            total.fill(0)
            count.fill(0)
            solved = {}
            for name in families:
                if name not in members:
                    continue
                nodes, weights, target, alpha, slots = rows[name]
                gap, gradient = _geometry(name, projected[nodes], target)
                response = np.sum(weights * np.sum(gradient**2, axis=-1), axis=-1)
                change = np.zeros_like(gap)
                np.divide(-gap - alpha * multiplier[name][slots], response + alpha,
                          out=change, where=response > 0)
                np.add.at(count, nodes, np.where((response > 0)[:, None] & (weights > 0), 1, 0).astype(dtype))
                solved[name] = change, gradient, response > 0
            for name, (change, gradient, positive) in solved.items():
                nodes, weights, _, _, slots = rows[name]
                change *= pbd_row_scale(count[nodes], dtype)
                multiplier[name][slots] += change
                # Unsolved rows add nothing: a NaN gradient times a zero change
                # is NaN and would move every endpoint, fixed ones included.
                contribution = (change[:, None] * weights)[..., None] * gradient
                np.add.at(total, nodes, np.where(positive[:, None, None], contribution, 0))
            np.add(projected, total, out=projected, where=total != 0)
        for name, (nodes, _, target, _, (env, slot)) in rows.items():
            residual[name][env, sweep, slot] = _geometry(name, projected[nodes], target)[0]

    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return MixedScheduleStep(prediction.predicted_position, projected, recovered, multiplier, residual)
