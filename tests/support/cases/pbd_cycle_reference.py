"""Row-wise XPBD references. Only the environment axis is parallel."""

from typing import NamedTuple

import numpy as np


class Round(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: dict
    residual: dict


class Frame(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    claimed_slot: np.ndarray
    initial_multiplier: np.ndarray
    multiplier: np.ndarray
    valid: np.ndarray
    records: list


def _predict(dt, position, velocity, acceleration, mass, valid):
    moving = valid & (mass > 0)
    free = position + (velocity + acceleration * dt) * dt
    return np.where(moving[..., None], free, np.where(valid[..., None], position, 0)), moving


def _dot(left, right):
    product = left * right
    return product[:, 0] + product[:, 1] + product[:, 2]


def _length(edge):
    return np.hypot(np.hypot(edge[:, 0], edge[:, 1]), edge[:, 2])


def _cross(left, right):
    return np.column_stack([left[:, first] * right[:, second] - left[:, second] * right[:, first]
                            for first, second in ((1, 2), (2, 0), (0, 1))])


def _geometry(name, points, target):
    first, second = points[:2]
    if name == 'distance':
        delta = first - second
        length = _length(delta)
        direction = delta / np.where(length > 0, length, 1)[:, None]
        return length - target, (direction, -direction)

    third = points[2]
    if name == 'area':
        normal = _cross(second - first, third - first)
        size = np.sqrt(_dot(normal, normal))
        axis = normal / np.where(size > 0, size, 1)[:, None]
        sides = second - third, third - first, first - second
        return size / 2 - target, tuple(_cross(side, axis) / 2 for side in sides)

    left, right = first - second, third - second
    span_left, span_right = _length(left), _length(right)
    defined = (span_left > 0) & (span_right > 0)
    scale_left = np.where(defined, span_left, 1)[:, None]
    scale_right = np.where(defined, span_right, 1)[:, None]
    unit_left, unit_right = left / scale_left, right / scale_right
    bend = _cross(left, right) / scale_left / scale_right
    start = _cross(bend, unit_left) / scale_left
    end = _cross(unit_right, bend) / scale_right
    gap = np.where(defined, _dot(unit_left, unit_right) - target, 0)
    return gap, (start, -start - end, end)


def mixed_rounds(dt, position, velocity, acceleration, inv_mass, valid, families, schedule):
    """Yield prediction and every committed round, including unscheduled residuals."""
    predicted, moving = _predict(dt, position, velocity, acceleration, inv_mass, valid)
    current = predicted.copy()
    multipliers = {name: np.zeros_like(family.rest) for name, family in families.items()}
    rows = []
    for name in ('distance', 'angle', 'area'):
        family = families[name]
        for slot, nodes in enumerate(family.endpoints):
            enabled = family.valid[:, slot] & valid[:, nodes].all(axis=1)
            rows.append((name, slot, nodes, enabled, family.rest[:, slot], family.compliance[:, slot] / (dt * dt)))

    for index, groups in enumerate([(), *schedule]):
        for group in groups:
            snapshot = current.copy()
            shifts = np.zeros_like(current)
            # Every row of the group is solved from one snapshot (a synchronous, Jacobi group). Its change is then
            # scaled by one over the largest number of the group's solved rows at any of its movable nodes, for the
            # multiplier and the motion alike, so the scaled moves at a node add up to at most one row's.
            count = np.zeros(inv_mass.shape, current.dtype)
            solved = []
            for name, slot, nodes, enabled, target, alpha in rows:
                if name not in group:
                    continue
                gap, gradients = _geometry(name, [snapshot[:, node] for node in nodes], target)
                terms = list(zip(nodes, gradients, strict=True))
                response = sum(inv_mass[:, node] * _dot(grad, grad) for node, grad in terms)
                active = enabled & (response > 0)
                value = multipliers[name][:, slot]
                change = np.zeros_like(value)
                change[active] = -(gap + alpha * value)[active] / (response + alpha)[active]
                for node in nodes:
                    count[:, node] += active & (inv_mass[:, node] > 0)
                solved.append((name, slot, terms, change))
            for name, slot, terms, change in solved:
                largest = np.max([count[:, node] for node, _ in terms], axis=0)
                change *= np.reciprocal(np.maximum(largest, 1))
                multipliers[name][:, slot] += change
                for node, grad in terms:
                    shifts[:, node] += (inv_mass[:, node] * change)[:, None] * grad
            current += shifts
        residual = {name: np.zeros_like(value) for name, value in multipliers.items()}
        if index:
            for name, slot, nodes, enabled, target, _ in rows:
                gap, _ = _geometry(name, [current[:, node] for node in nodes], target)
                residual[name][enabled, slot] = gap[enabled]
        speed = np.where(moving[..., None], (current - position) / dt, 0)
        yield Round(predicted, current.copy(), speed, {key: val.copy() for key, val in multipliers.items()}, residual)


def distance_frame(dt, position, velocity, acceleration, inv_mass, valid, family, ids, iterations, previous=None):
    """Index only the last solved frame by physical identity, never by storage slot."""
    predicted, moving = _predict(dt, position, velocity, acceleration, inv_mass, valid)
    current = predicted.copy()
    pairs, rest, softness, enabled = family
    claimed = np.full(rest.shape, -1, np.intp)
    seed = np.zeros_like(rest)
    solved = np.zeros_like(enabled)
    multiplier = np.zeros_like(rest)
    records = [{} for _ in position]
    for env, row in enumerate(records):
        edges = []
        for slot, (left, right) in enumerate(pairs):
            if not (enabled[env, slot] and valid[env, left] and valid[env, right]):
                continue
            soft = softness[env, slot]
            key = (ids[env, slot], frozenset((left, right)), rest[env, slot], soft > 0)
            weight = inv_mass[env, left] + inv_mass[env, right]
            if not weight:
                continue
            edges.append((slot, left, right, key, weight, soft))
            if not iterations or previous is None or key not in previous[env]:
                continue
            old, duration, material, value = previous[env][key]
            # A row is claimed where it is usable at the prediction; its seed is half the force-preserving one.
            if _length((predicted[env, left] - predicted[env, right])[None])[0]:
                claimed[env, slot] = old
                ratio = dt / duration
                seed[env, slot] = value * (ratio * ratio * 0.5) * (material / soft if soft else 1)
        # The seeds move the prediction all at once, a synchronous round: each takes one over the largest number of
        # claimed rows at its movable nodes, then they are applied row after row.
        count = np.zeros(len(inv_mass[env]), seed.dtype)
        for slot, left, right, *_ in edges:
            if claimed[env, slot] >= 0:
                count[[left, right]] += 1
        count *= moving[env]
        for slot, left, right, *_ in edges:
            if claimed[env, slot] < 0:
                continue
            seed[env, slot] *= np.reciprocal(max(count[left], count[right], seed.dtype.type(1)))
            delta = current[env, left] - current[env, right]
            length = _length(delta[None])[0]
            if length:
                multiplier[env, slot] = seed[env, slot]
                _move(current[env], inv_mass[env], left, right, seed[env, slot] * (delta / length))

        for _ in range(iterations):
            for slot, left, right, _key, weight, soft in edges:
                delta = current[env, left] - current[env, right]
                length = _length(delta[None])[0]
                solved[env, slot] = length > 0
                if length:
                    alpha = soft / (dt * dt)
                    gap = length - rest[env, slot]
                    change = -(gap + alpha * multiplier[env, slot]) / (weight + alpha)
                    multiplier[env, slot] += change
                    _move(current[env], inv_mass[env], left, right, change * (delta / length))
        for slot, _, _, key, _, soft in edges:
            if solved[env, slot]:
                row[key] = slot, dt, soft, multiplier[env, slot]
    multiplier[~solved] = 0
    speed = np.where(moving[..., None], (current - position) / dt, 0)
    return Frame(predicted, current, speed, claimed, seed, multiplier, solved, records)


def _move(points, weights, left, right, correction):
    points[left] += weights[left] * correction
    points[right] -= weights[right] * correction
