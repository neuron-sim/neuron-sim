"""Budgeted regional Jacobi scans of rigid and compliant distance constraints."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class RegionIterations(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    schedule: np.ndarray
    rounds: np.ndarray
    used_budget: np.ndarray
    unfinished: np.ndarray


def _select(residual, rounds, minimum, weight, unfinished):
    owed = unfinished & (rounds < minimum)
    least = np.min(np.where(owed, rounds, np.iinfo(rounds.dtype).max), axis=1, keepdims=True)
    eligible = np.where(owed.any(axis=1, keepdims=True), owed & (rounds == least), unfinished)
    return np.argmax(np.where(eligible, weight * residual, -1), axis=1)


def pbd_region_iterations(timestep, position, velocity, acceleration, inv_mass, rest_length, compliance,
                          endpoints, valid, constraint_valid, region_id, region_weight, min_rounds,
                          budget, max_scans, tolerance=1e-4) -> RegionIterations:
    """Predict once, spend at most min(budget[e], max_scans) scans, then recover velocity.

    Shared endpoints (C,2) index (E,P,3) particles. Each live (E,C) region_id
    indexes (E,R) weights and minimum counts. One (E,) budget unit buys one
    whole region scan, a synchronous Jacobi round: each solvable scanned edge's
    multiplier change is scaled by the reciprocal of the largest count of such
    edges at either end, then updates its multiplier and moves both ends (a
    plain sum over-shoots by up to a node's edge count, a divergent iteration on
    a mesh; one scale per edge keeps multiplier and motion consistent, so
    compliance keeps its meaning). schedule (E,max_scans)
    is padded with -1. Zero compliance gives rigid distance projection.

    Recompute each region's maximum absolute XPBD residual divided by rest
    length (unit scale for zero rest) after every commit. Solvable regions
    below minimum go first, fewest completed rounds first. Otherwise only
    residuals above tolerance remain unfinished. Within either tier prefer
    larger weight times residual, then smaller ID. Weight affects priority
    only. Empty and currently unsolvable regions do not request scans.
    """
    dt = np.asarray(timestep, dtype=position.dtype)
    tol = np.asarray(tolerance, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0 or tol.ndim or not np.isfinite(tol) or tol < 0:
        raise ValueError('expected positive finite timestep and nonnegative finite tolerance')
    if not isinstance(max_scans, (int, np.integer)) or isinstance(max_scans, bool) or max_scans < 0:
        raise ValueError('expected nonnegative integer scan cap')
    count = len(position)
    if region_weight.ndim != 2 or len(region_weight) != count or min_rounds.shape != region_weight.shape:
        raise ValueError('expected (E,R) region tables')
    if (budget.shape != (count,) or any(table.dtype.kind not in 'iu' or np.any(table < 0)
                                        for table in (budget, min_rounds))):
        raise ValueError('expected nonnegative integer budgets (E,) and minimum rounds')
    if any(table.dtype != position.dtype for table in (region_weight, rest_length, compliance)):
        raise TypeError('expected region and edge parameters in particle precision')
    if not np.all(np.isfinite(region_weight) & (region_weight >= 0)):
        raise ValueError('expected finite nonnegative region weights')
    if (endpoints.ndim != 2 or endpoints.shape[1] != 2 or endpoints.dtype.kind not in 'iu'
            or np.any(endpoints < 0) or np.any(endpoints >= position.shape[1])):
        raise ValueError('expected in-range integer endpoint pairs')
    if (any(table.shape != (count, len(endpoints)) for table in (region_id, rest_length, compliance, constraint_valid))
            or region_id.dtype.kind not in 'iu' or constraint_valid.dtype != np.bool_):
        raise ValueError('expected (E,C) edge tables, integer region IDs and boolean validity')

    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    projected = prediction.predicted_position.copy()
    env, slot = np.nonzero(constraint_valid & valid[:, endpoints].all(axis=-1))
    region = region_id[env, slot]
    if np.any(region < 0) or np.any(region >= region_weight.shape[1]):
        raise ValueError('live region ID out of range')
    rest, soft = rest_length[env, slot], compliance[env, slot]
    if not all(np.all(np.isfinite(values) & (values >= 0)) for values in (rest, soft)):
        raise ValueError('expected finite nonnegative live rest lengths and compliance')
    alpha = soft / (dt * dt)
    scale = np.where(rest > 0, rest, 1)
    left, right = endpoints[slot].T
    mass_sum = inv_mass[env, left] + inv_mass[env, right]
    multiplier = np.zeros_like(compliance)
    rounds = np.zeros(region_weight.shape, dtype=np.int64)
    used = np.zeros(count, dtype=np.int64)
    schedule = np.full((count, max_scans), -1, dtype=np.int64)
    for scan in range(int(max_scans) + 1):
        delta = projected[env, left] - projected[env, right]
        length = np.hypot.reduce(delta, axis=-1)
        solvable = (length > 0) & (mass_sum > 0)
        error = length - rest + alpha * multiplier[env, slot]
        residual = np.full_like(region_weight, -1)
        np.maximum.at(residual, (env, region), np.where(solvable, np.abs(error) / scale, -1))
        unfinished = (residual >= 0) & ((rounds < min_rounds) | (residual > tol))
        active = np.flatnonzero((used < budget) & unfinished.any(axis=1))
        if scan == max_scans or not active.size:
            break
        chosen = _select(residual, rounds, min_rounds, region_weight, unfinished)[active]
        schedule[active, scan] = chosen
        rounds[active, chosen] += 1
        used[active] += 1
        take = solvable & (region == schedule[env, scan])
        rows, first, second = env[take], left[take], right[take]
        change = -error[take] / (mass_sum[take] + alpha[take])
        count = np.zeros(projected.shape[:-1], projected.dtype)
        np.add.at(count, (rows, first), 1)
        np.add.at(count, (rows, second), 1)
        change *= pbd_row_scale(np.stack((count[rows, first], count[rows, second]), axis=-1), change.dtype)
        multiplier[rows, slot[take]] += change
        correction = change[:, None] * (delta[take] / length[take, None])
        total = np.zeros_like(projected)
        np.add.at(total, (rows, first), inv_mass[rows, first, None] * correction)
        np.add.at(total, (rows, second), -inv_mass[rows, second, None] * correction)
        projected += total
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return RegionIterations(prediction.predicted_position, projected, recovered, multiplier,
                            schedule, rounds, used, unfinished)
