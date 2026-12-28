"""Bounded material volume history and simultaneous tetrahedral XPBD."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class VolumeRelaxationStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    material_volume: np.ndarray
    volume: np.ndarray
    multiplier: np.ndarray
    solvable: np.ndarray


def _geometry(vertices):
    edges = vertices[:, :, 1:] - vertices[:, :, :1]
    first, second, third = np.moveaxis(edges, 2, 0)
    normal = np.cross(second, third)
    volume = np.sum(first * normal, axis=-1) / 6
    tail = np.stack((normal, np.cross(third, first), np.cross(first, second)), axis=2)
    gradient = np.concatenate((-tail.sum(axis=2, keepdims=True), tail), axis=2) / 6
    return volume, gradient


def pbd_volume_relaxation(timestep, position, velocity, acceleration, inv_mass, endpoints, rest_volume,
                          material_volume, relaxation_time, recovery_time, min_ratio, max_ratio, compliance,
                          valid, constraint_valid, reset, iterations, substeps) -> VolumeRelaxationStep:
    """Advance particles and return the last substep plus persistent material volume.

    Particle vectors (E,P,3) include mass-adjusted acceleration. Inverse mass
    and validity are (E,P); shared indices (C,4) address four distinct nodes.
    All cell arrays are (E,C). Pass material_volume back in the same slots;
    reset restores signed rest_volume once at entry, even for disabled cells.

    With predicted volume V held constant for h, integrate exactly
    dM/dt = (V-M)/relaxation_time + (rest_volume-M)/recovery_time,
    then clamp M/rest_volume to [min_ratio,max_ratio] containing 1. Fixed
    geometry still ages. Flat, inverted or non-finite predictions freeze M but may be
    projected. Disabled, invalid, repeated-index or zero-rest cells neither
    age nor project. Active history is clamped at entry if bounds changed.
    Zero response skips projection. Zero iterations still advance time. Each
    round scales a cell's multiplier change by the reciprocal of the largest
    number of projected cells (active with a positive response, whatever their
    error) at any of its nodes, then updates the multiplier and moves the nodes
    by that same change: a plain sum over-shoots by up to a node's cell count,
    a divergent iteration on a tetrahedral mesh, while the scaled change keeps
    multiplier and motion consistent, so a compliant cell settles at its
    compliance.
    """
    for count, minimum in ((iterations, 0), (substeps, 1)):
        if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count < minimum:
            raise ValueError('expected nonnegative iterations and positive substeps')
    step = np.asarray(timestep, dtype=position.dtype) / position.dtype.type(substeps)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected a finite positive scalar substep')
    if position.ndim != 3 or position.shape[-1] != 3 or valid.shape != position.shape[:2] or valid.dtype != bool:
        raise ValueError('expected (E,P,3) positions and boolean (E,P) validity')
    if (endpoints.ndim != 2 or endpoints.shape[1] != 4 or endpoints.dtype.kind not in 'iu'
            or np.any(endpoints >= position.shape[1]) or np.any(endpoints < 0)):
        raise ValueError('expected in-range tetrahedron indices (C,4)')
    shape = (len(position), len(endpoints))
    parameters = (rest_volume, material_volume, relaxation_time, recovery_time, min_ratio, max_ratio, compliance)
    if any(array.shape != shape for array in (*parameters, constraint_valid, reset)):
        raise ValueError('expected (E,C) cell arrays')
    if constraint_valid.dtype != bool or reset.dtype != bool or any(arr.dtype != position.dtype for arr in parameters):
        raise TypeError('expected boolean masks and matching particle and material precision')

    distinct = (np.diff(np.sort(endpoints, axis=1), axis=1) != 0).all(axis=1)
    active = constraint_valid & valid[:, endpoints].all(axis=-1) & distinct & (rest_volume != 0)
    material = np.where(reset, rest_volume, material_volume)
    if (any(not np.isfinite(arr[active]).all() for arr in (material, rest_volume, *parameters[2:]))
            or np.any(relaxation_time[active] <= 0) or np.any(recovery_time[active] <= 0)
            or np.any(min_ratio[active] <= 0) or np.any(min_ratio[active] > 1)
            or np.any(max_ratio[active] < 1) or np.any(compliance[active] < 0)):
        raise ValueError('invalid active material parameters')

    rest = rest_volume[active]
    lower, upper = rest * min_ratio[active], rest * max_ratio[active]
    low, high = np.minimum(lower, upper), np.maximum(lower, upper)
    material[active] = np.clip(material[active], low, high)
    loading = 1 / relaxation_time[active]
    rate = loading + 1 / recovery_time[active]
    share = loading / rate
    fraction = -np.expm1(-step * rate)
    alpha = np.zeros_like(compliance)
    alpha[active] = compliance[active] / (step * step)
    weights = np.where(valid, inv_mass, 0)[:, endpoints]
    unit_mass = np.where(inv_mass > 0, 1, inv_mass)
    for _ in range(substeps):
        prediction = pbd_predict(step, position, velocity, unit_mass, acceleration, (0, 0, 0), valid)
        projected = prediction.predicted_position.copy()
        volume, gradient = _geometry(projected[:, endpoints])
        measured = volume[active]
        oriented = (measured != 0) & np.isfinite(measured) & (np.signbit(measured) == np.signbit(rest))
        target = rest + (measured - rest) * share
        old = material[active]
        material[active] = np.where(oriented, np.clip(old + fraction * (target - old), low, high), old)

        multiplier = np.zeros_like(compliance)
        for iteration in range(iterations + 1):
            response = np.sum(weights * np.sum(gradient * gradient, axis=-1), axis=-1)
            solvable = active & (response > 0)
            if iteration == iterations:
                break
            change = np.zeros_like(multiplier)
            residual = volume[solvable] - material[solvable] + alpha[solvable] * multiplier[solvable]
            change[solvable] = -residual / (response[solvable] + alpha[solvable])
            count = np.zeros(projected.shape[:-1], projected.dtype)
            np.add.at(count, (slice(None), endpoints), np.broadcast_to(solvable[..., None], solvable.shape + (4,)))
            change *= pbd_row_scale(count[:, endpoints], projected.dtype)
            multiplier += change
            correction = (weights * change[..., None])[..., None] * gradient
            total = np.zeros_like(projected)
            np.add.at(total, (slice(None), endpoints), correction)
            np.add(projected, total, out=projected, where=total != 0)
            volume, gradient = _geometry(projected[:, endpoints])
        velocity = pbd_velocity_recovery(step, position, projected, inv_mass, valid)
        position = projected
    return VolumeRelaxationStep(prediction.predicted_position, position, velocity, material,
                                volume, multiplier, solvable)
