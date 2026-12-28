"""Explicit conservative heat exchange between MPM particles and rigid samples."""

from math import prod
from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held
from neuron_sim.primitives.vector_math.reference import quat_to_mat
from neuron_sim.mpm.core.mpm_quadratic_transfer.reference import _stencil


class RigidHeat(NamedTuple):
    grid_capacity: np.ndarray
    grid_heat: np.ndarray
    grid_temperature: np.ndarray
    boundary_heat: np.ndarray
    grid_heat_new: np.ndarray
    grid_temperature_new: np.ndarray
    particle_heat: np.ndarray
    particle_temperature: np.ndarray
    body_heat: np.ndarray
    body_temperature: np.ndarray
    bad: np.ndarray


def _support(position, active, geometry, capacity=None):
    index, _, weight, _ = _stencil(position, active, *geometry)
    if capacity is not None:
        env, sample, slot = np.nonzero(weight)
        empty = ~held(capacity[env, index[env, sample, slot]])
        weight[env[empty], sample[empty], slot[empty]] = 0
    env, sample, slot = np.nonzero(weight)
    fraction = weight[env, sample, slot] / weight.sum(axis=-1)[env, sample]
    return env, sample, index[env, sample, slot], fraction


@np.errstate(invalid='ignore', divide='ignore', over='ignore', under='ignore')
def run(position, mass, specific_heat, temperature, valid, origin, spacing, grid_shape, dt, *,
        xpos, xquat, body_capacity, body_temperature, body_id, local_point, conductance,
        enabled=True, fixed=False) -> RigidHeat:
    """Exchange once at step-start temperatures; caller chooses a stable dt.

    Particle and body states are (env, particle/body), vectors append xyz or
    unit wxyz. Grid nodes are z fastest. Particle support is normalized after
    clipping. Each body_id slot (env, sample) or (sample,) distributes its
    total conductance over occupied nodes using the same quadratic basis at
    xpos + R(xquat) local_point. Samples may share nodes and bodies.

    boundary_heat, particle_heat and body_heat are increments into each
    recipient. Fixed bodies report reaction heat but keep their temperature.
    Invalid active data or nonfinite results flag the environment, zero its
    grid and exchanges and preserve input temperatures. Disabled slots and
    particles with nonpositive mass or specific heat do not participate. A grid
    node whose capacity is at or below the smallest normal number of the dtype is
    empty (``mpm_grid_update.static.held``: its reciprocal is inf on the device).
    """
    dtype = mass.dtype
    fields = (position, specific_heat, temperature, xpos, xquat, body_temperature)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise TypeError('expected matching float32 or float64 states')
    if (mass.ndim != 2 or position.shape != (*mass.shape, 3) or valid.dtype != np.bool_
            or not mass.shape == specific_heat.shape == temperature.shape == valid.shape):
        raise ValueError('inconsistent particle fields')
    batch = len(mass)
    bodies = body_temperature.shape
    if len(bodies) != 2 or bodies[0] != batch or xpos.shape != (*bodies, 3) or xquat.shape != (*bodies, 4):
        raise ValueError('inconsistent rigid states')
    shape = np.asarray(grid_shape)
    origin, spacing = np.asarray(origin, dtype), np.asarray(spacing, dtype)
    if (shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 0)
            or prod(map(int, shape)) > np.iinfo(np.int32).max or origin.shape != (3,)
            or spacing.shape not in ((), (3,)) or not np.isfinite(origin).all()
            or not np.isfinite(spacing).all() or np.any(spacing <= 0)):
        raise ValueError('invalid grid geometry')
    geometry = origin, spacing, shape.astype(np.intp)
    dt = np.broadcast_to(np.asarray(dt, dtype), (batch,))
    body_capacity = np.broadcast_to(np.asarray(body_capacity, dtype), bodies)
    fixed = np.broadcast_to(fixed, bodies)
    body_id, enabled, conductance = np.broadcast_arrays(body_id, enabled, np.asarray(conductance, dtype))
    if body_id.dtype.kind not in 'iu' or enabled.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected integer body IDs and boolean masks')
    slots = (batch, body_id.shape[-1] if body_id.ndim else 1)
    body_id, enabled, conductance = (np.broadcast_to(field, slots) for field in (body_id, enabled, conductance))
    local_point = np.broadcast_to(np.asarray(local_point, dtype), (*slots, 3))

    active = valid & (mass > 0) & (specific_heat > 0)
    bad = ~np.isfinite(dt) | (dt < 0)
    bad |= (valid & (~np.isfinite(mass) | ~np.isfinite(specific_heat))).any(axis=1)
    bad |= (active & (~np.isfinite(position).all(axis=-1) | ~np.isfinite(temperature))).any(axis=1)
    legal = (body_id >= 0) & (body_id < bodies[1]) & np.isfinite(conductance) & (conductance >= 0)
    bad |= (enabled & ~legal).any(axis=1)
    live = enabled & legal & (conductance > 0)
    rows, samples = np.nonzero(live)
    owner = rows, body_id[rows, samples]
    quat = xquat[owner]
    points = np.zeros((*slots, 3), dtype)
    points[rows, samples] = xpos[owner] + (quat_to_mat(quat) @ local_point[rows, samples, :, None])[..., 0]
    invalid = (~np.isfinite(points[rows, samples]).all(axis=-1) | ~np.isfinite(body_temperature[owner])
               | ~(np.sum(quat**2, axis=-1) > 0)
               | (~fixed[owner] & (~np.isfinite(body_capacity[owner]) | (body_capacity[owner] <= 0))))
    bad[rows[invalid]] = True

    env, particle, node, fraction = _support(position, active & ~bad[:, None], geometry)
    amount = fraction * (mass[env, particle] * specific_heat[env, particle])
    capacity = np.zeros((batch, prod(map(int, shape))), dtype)
    heat = np.zeros_like(capacity)
    np.add.at(capacity, (env, node), amount)
    np.add.at(heat, (env, node), amount * temperature[env, particle])
    occupied = held(capacity)
    initial = np.divide(heat, capacity, out=np.zeros_like(heat), where=occupied)

    rows, samples, nodes, weight = _support(points, live & ~bad[:, None], geometry, capacity)
    owner = rows, body_id[rows, samples]
    flow = dt[rows] * conductance[rows, samples] * weight * (body_temperature[owner] - initial[rows, nodes])
    change = np.zeros_like(heat)
    reaction = np.zeros_like(body_temperature)
    np.add.at(change, (rows, nodes), flow)
    np.add.at(reaction, owner, -flow)
    updated_body = body_temperature.copy()
    dynamic = ~fixed & (reaction != 0)
    updated_body[dynamic] += reaction[dynamic] / body_capacity[dynamic]

    delta = np.divide(change, capacity, out=np.zeros_like(heat), where=occupied)
    increment = np.zeros_like(temperature)
    np.add.at(increment, (env, particle), fraction * delta[env, node])
    updated = temperature.copy()
    moving = increment != 0
    updated[moving] += increment[moving]
    received = np.zeros_like(temperature)
    received[moving] = mass[moving] * specific_heat[moving] * increment[moving]

    grid = capacity, heat, initial, change, heat + change, initial + delta
    for field in (*grid, received, reaction):
        bad |= ~np.isfinite(field).all(axis=1)
    bad |= (moving & ~np.isfinite(updated)).any(axis=1) | (dynamic & ~np.isfinite(updated_body)).any(axis=1)
    for field in (*grid, received, reaction):
        field[bad] = 0
    updated[bad] = temperature[bad]
    updated_body[bad] = body_temperature[bad]
    return RigidHeat(*grid, received, updated, reaction, updated_body, bad)
