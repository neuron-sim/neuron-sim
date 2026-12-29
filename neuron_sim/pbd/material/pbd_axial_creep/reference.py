"""Bounded axial creep under piecewise constant prescribed stress."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_compliant_step.reference import pbd_compliant_step
from neuron_sim.pbd.material.pbd_axial_creep.static import AxialCreepHistory as AxialCreepHistory


class AxialCreepStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    history: AxialCreepHistory


def pbd_axial_creep(timestep, position, velocity, acceleration, inv_mass, original_length, compliance,
                    endpoints, valid, constraint_valid, iterations, material_id, stress, threshold,
                    creep_time, min_ratio, max_ratio, *, duration=None, history=None) -> AxialCreepStep:
    """Update permanent lengths once, then take one compliant PBD step.

    Edge fields are (E,C), except shared integer endpoints (C,2). Stress
    and threshold are in units of a reference stress; positive is tension.
    During exposure duration (default full step), dR/dt = (B-R) *
    max(abs(stress)-threshold, 0) / creep_time. B is original_length times
    max_ratio in tension or min_ratio in compression. Accumulated creep is
    total absolute length travelled, not net extension. Stress drives only
    creep; supply external motion through particle acceleration separately.

    Keep environment and edge slots stable. Changing integer material ID,
    unordered endpoints or original length starts fresh. Disabled or padded
    edges freeze matching history. Prescribed stress can act even on clamped
    material; projection rounds (including zero) do not affect exposure.
    """
    dtype = position.dtype
    step = np.asarray(timestep, dtype=dtype)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected finite positive scalar timestep')
    if (position.ndim != 3 or position.shape[-1] != 3 or valid.shape != position.shape[:2]
            or endpoints.ndim != 2 or endpoints.shape[1] != 2 or endpoints.dtype.kind not in 'iu'
            or np.any(endpoints < 0) or np.any(endpoints >= position.shape[1])):
        raise ValueError('expected (E,P,3) positions, (E,P) validity and in-range integer pairs')
    shape = (len(position), len(endpoints))
    if duration is None:
        duration = np.broadcast_to(step, shape)
    fields = (original_length, compliance, stress, threshold, creep_time, min_ratio, max_ratio, duration)
    if any(field.shape != shape for field in (*fields, material_id, constraint_valid)):
        raise ValueError('expected (E,C) edge arrays')
    if (valid.dtype != bool or constraint_valid.dtype != bool or material_id.dtype.kind not in 'iu'
            or dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields)):
        raise TypeError('expected boolean masks, integer material IDs and matching floating precision')

    active = constraint_valid & valid[:, endpoints].all(axis=-1)
    rest = original_length.copy()
    accumulated = np.zeros_like(rest)
    pairs = np.sort(endpoints, axis=1)
    if history is not None:
        lengths = (history.original_length, history.rest_length, history.accumulated_creep)
        if (history.material_id.shape != shape or history.material_id.dtype.kind not in 'iu'
                or history.endpoints.shape != pairs.shape or history.endpoints.dtype.kind not in 'iu'
                or any(field.shape != shape or field.dtype != dtype for field in lengths)):
            raise ValueError('incompatible creep history')
        keep = ((history.material_id == material_id) & (history.original_length == original_length)
                & (history.endpoints == pairs).all(axis=1))
        rest[keep] = history.rest_length[keep]
        accumulated[keep] = history.accumulated_creep[keep]

    lower = original_length[active] * min_ratio[active]
    upper = original_length[active] * max_ratio[active]
    previous = rest[active]
    if (any(not np.isfinite(field[active]).all() for field in (*fields, rest, accumulated))
            or np.any(original_length[active] <= 0) or np.any(lower <= 0) or not np.isfinite(upper).all()
            or np.any(min_ratio[active] > 1) or np.any(max_ratio[active] < 1)
            or np.any((previous < lower) | (previous > upper)) or np.any(accumulated[active] < 0)
            or np.any(threshold[active] < 0) or np.any(creep_time[active] <= 0)
            or np.any((duration[active] < 0) | (duration[active] > step))):
        raise ValueError('invalid active creep parameters or history')
    load = stress[active]
    excess = np.maximum(np.abs(load) - threshold[active], 0)
    fraction = -np.expm1(-excess * duration[active] / creep_time[active])
    target = np.where(load > 0, upper, lower)
    updated = np.clip(previous + fraction * (target - previous), lower, upper)
    rest[active] = updated
    accumulated[active] += np.abs(updated - previous)
    state = AxialCreepHistory(material_id.copy(), pairs, original_length.copy(), rest, accumulated)
    result = pbd_compliant_step(step, position, velocity, acceleration, inv_mass, rest, compliance,
                                endpoints, valid, constraint_valid, iterations, 1)
    return AxialCreepStep(*result, state)
