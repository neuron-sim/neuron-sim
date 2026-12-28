"""Regional stress-free surface growth and coupled area/stretch projection."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_area_step.reference import _area_gradients
from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.material.pbd_surface_fiber.reference import _fiber_coefficients, _fiber_gradients
from neuron_sim.pbd.material.pbd_triangle_conformal.reference import _joint_delta
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class SurfaceGrowthStep(NamedTuple):
    material: np.ndarray
    rest_metric: np.ndarray
    rest_area: np.ndarray
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    reaction_force: np.ndarray


def _grow_chart(material, direction, rate, duration, lower, upper, active):
    """Stop both principal log stretches when the reference area hits a bound."""
    edges = material[..., 1:, :] - material[..., :1, :]
    first, second = np.moveaxis(edges, -2, 0)
    area = abs(first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]) / 2
    length = np.hypot(direction[..., 0], direction[..., 1])
    enabled = active & (area > 0) & (length > 0)
    unit = direction / np.where(enabled, length, 1)[..., None]
    trace = rate.sum(axis=-1)
    bound = np.where(trace > 0, upper, lower)
    limited = enabled & (trace != 0)
    stop = np.zeros_like(area)
    stop[limited] = np.log(bound[limited] / area[limited]) / trace[limited]
    elapsed = np.where(limited, np.minimum(duration, np.maximum(stop, 0)), duration)
    scales = np.exp(rate * np.where(enabled, elapsed, 0)[..., None])
    along, across = np.moveaxis(scales, -1, 0)
    axial = (edges @ unit[..., None]) * unit[..., None, :]
    change = (across - 1)[..., None, None] * edges + (along - across)[..., None, None] * axial
    grown = material.copy()
    np.add(grown[..., 1:, :], change, out=grown[..., 1:, :], where=enabled[..., None, None] & (change != 0))
    updated = grown[..., 1:, :] - grown[..., :1, :]
    metric = updated @ updated.swapaxes(-1, -2)
    rest_area = np.where(limited & (stop >= 0) & (duration >= stop), bound, area * along * across)
    return grown, metric, rest_area, enabled


def _growth_load(points, weights, rest_area, coefficients):
    """Solve the two hard constraints together, prioritizing area at rank one.

    Return the per-node loads and whether the face is solved: one joint solve, so one row, counted when
    either constraint has a positive weighted response.
    """
    area, normal = _area_gradients(points)
    stretch, axial = _fiber_gradients(points, coefficients)
    weighted = weights[..., None] * normal
    response = np.sum(weighted * normal, axis=(-2, -1))
    coupling = np.sum(weighted * axial, axis=(-2, -1))
    scale = np.sum(weights[..., None] * axial**2, axis=(-2, -1))
    dependent = (response > 0) & (response * scale - coupling**2 <= np.finfo(area.dtype).eps * response * scale)
    axial[dependent] = 0
    gradients = np.stack((normal, axial), axis=-3)
    residual = np.stack((area - rest_area, stretch - 1), axis=-1)
    delta = _joint_delta(residual, gradients, weights, 0, 0)
    return np.sum(delta[..., None, None] * gradients, axis=-3), (response > 0) | (scale > 0)


def pbd_surface_growth(timestep, position, velocity, acceleration, inv_mass, material, direction,
                       region, growth_rate, effective_time, lower, upper, triangles, valid,
                       constraint_valid, iterations) -> SurfaceGrowthStep:
    """Grow once, then perform hard Jacobi projections on (E,P,3) particles.

    Shared triangles (F,3) and region IDs (F,) select (E,R,2) log length
    rates along/across each (E,F,2) UV direction and (E,R) growth times.
    Positive absolute area limits (E,F) stop outward growth. Pass the returned
    (E,F,3,2) UV chart into the next step. rest_metric is the edge Gram matrix.
    reaction_force is the constraint load on fixed nodes, accumulated over rounds.
    The area and stretch rows of a face are one joint solve, so one row per
    face. Each round scales a face's load by the reciprocal of the largest
    number of solved faces at any of its nodes, then moves the nodes and books
    the reaction with that same load: a plain sum over-shoots by up to a
    node's face count, a divergent iteration on a mesh, while a scaled load
    keeps motion and reaction consistent.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu':
        raise ValueError('expected integer triangle triples')
    if np.any(triangles < 0) or np.any(triangles >= position.shape[1]):
        raise ValueError('particle index out of range')
    shape = (len(position), len(triangles))
    if constraint_valid.shape != shape or constraint_valid.dtype != bool:
        raise ValueError('expected boolean face validity')
    if (material.shape != shape + (3, 2) or direction.shape != shape + (2,)
            or lower.shape != shape or upper.shape != shape):
        raise ValueError('expected per-face UVs, directions and area bounds')
    if (effective_time.ndim != 2 or effective_time.shape[0] != len(position)
            or growth_rate.shape != effective_time.shape + (2,)):
        raise ValueError('expected regional times and rate pairs')
    if (region.shape != (len(triangles),) or region.dtype.kind not in 'iu'
            or np.any(region < 0) or np.any(region >= effective_time.shape[1])):
        raise ValueError('expected one valid region index per triangle')
    if any(field.dtype != position.dtype for field in (material, direction, lower, upper, growth_rate, effective_time)):
        raise TypeError('growth data must match particle precision')
    active = constraint_valid & valid[:, triangles].all(axis=-1)
    rate = growth_rate[:, region]
    duration = effective_time[:, region]
    fields = material, direction, lower, upper, rate, duration
    if (not np.isfinite(inv_mass[valid]).all()
            or not all(np.isfinite(field[active]).all() for field in fields)
            or np.any(duration[active] < 0) or np.any(lower[active] <= 0) or np.any(lower[active] > upper[active])):
        raise ValueError('expected finite data, nonnegative growth time and ordered positive bounds')

    chart, metric, rest_area, enabled = _grow_chart(
        np.where(active[..., None, None], material, 0), np.where(active[..., None], direction, 0),
        np.where(active[..., None], rate, 0), np.where(active, duration, 0), lower, upper, active)
    coefficients = _fiber_coefficients(chart, np.where(enabled[..., None], direction, 0))
    weights = np.where(enabled[..., None], inv_mass[:, triangles], 0)
    projected = prediction.predicted_position.copy()
    reaction = np.zeros_like(position)
    for _ in range(iterations):
        load, solved = _growth_load(projected[:, triangles], weights, rest_area, coefficients)
        count = np.zeros(position.shape[:-1], position.dtype)
        np.add.at(count, (slice(None), triangles), np.broadcast_to(solved[..., None], solved.shape + (3,)))
        load *= pbd_row_scale(count[:, triangles], position.dtype)[..., None, None]
        total = np.zeros_like(position)
        np.add.at(total, (slice(None), triangles), load)
        reaction[prediction.fixed] += total[prediction.fixed]
        correction = np.where(prediction.dynamic, inv_mass, 0)[..., None] * total
        np.add(projected, correction, out=projected, where=correction != 0)
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    chart[~active] = material[~active]
    return SurfaceGrowthStep(chart, metric, rest_area, prediction.predicted_position, projected, recovered,
                             reaction / (dt * dt))
