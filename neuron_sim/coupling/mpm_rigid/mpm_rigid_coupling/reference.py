"""One explicit, two-way quadratic PIC / maximal-coordinate rigid substep."""

from typing import NamedTuple

import numpy as np

from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.mpm.domain.mpm_grid_boundary.reference import mpm_grid_boundary
from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.static import held
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection
from neuron_sim.mpm.core.mpm_quadratic_transfer.reference import _stencil


class CoupledStep(NamedTuple):
    grid_mass: np.ndarray
    grid_momentum: np.ndarray
    free_velocity: np.ndarray
    wall_velocity: np.ndarray
    grid_velocity: np.ndarray
    grid_impulse: np.ndarray
    body_impulse: np.ndarray
    angular_impulse: np.ndarray
    rigid: maximal_free_motion.FreeMotionResult
    particle_velocity: np.ndarray
    particle_position: np.ndarray


def _scatter(mass, velocity, index, weight, count):
    grid_mass = np.zeros((len(mass), count), dtype=mass.dtype)
    momentum = np.zeros((*grid_mass.shape, 3), dtype=mass.dtype)
    env, particle, slot = np.nonzero(weight > 0)
    target = env, index[env, particle, slot]
    amount = weight[env, particle, slot] * mass[env, particle]
    np.add.at(grid_mass, target, amount)
    np.add.at(momentum, target, amount[:, None] * velocity[env, particle])
    return grid_mass, momentum


def run(position, mass, velocity, valid, origin, spacing, grid_shape, dt, *,
        xpos, xquat, body_velocity, omega, body_mass, inertia, node_index, body_id,
        point, normal, friction=0, distance=0, enabled=True, fixed=False) -> CoupledStep:
    """Scatter, resolve known node contacts from old poses, advance bodies, gather once.

    Particle fields (env, particle) and grid geometry follow the quadratic transfer (z fastest,
    clipped support, no external forces). Rigid inputs follow maximal_free_motion.
    node_index and body_id are local integers on (env, contact) or (contact,).
    Only enabled slots need valid IDs; each node has at most one enabled owner.
    World application point and outward normal append xyz. The grid-boundary distance,
    friction and enabled broadcast over contacts. Supply fresh contacts each step.

    grid_momentum precedes contact; wall_velocity is per slot (zero if disabled). A node of
    mass at or below the smallest normal number of the dtype is empty (``mpm_grid_update.static.held``,
    as in the quadratic transfer): free velocity 0.
    Body impulses include reactions received by fixed supports, about the old COM
    for angular impulses. They are not applied again to the corrected grid.
    """
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in (mass, velocity, xpos)):
        raise TypeError('expected matching float32 or float64 fields')
    if (mass.ndim != 2 or valid.dtype != np.bool_ or valid.shape != mass.shape
            or position.shape != (*mass.shape, 3) or velocity.shape != position.shape or len(xpos) != len(mass)):
        raise ValueError('inconsistent particle or environment axes')
    shape = np.asarray(grid_shape)
    origin, spacing = np.asarray(origin, dtype=dtype), np.asarray(spacing, dtype=dtype)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape <= 0):
        raise ValueError('expected three positive grid sizes')
    count = int(shape[0]) * int(shape[1]) * int(shape[2])
    if (count > np.iinfo(np.int32).max or origin.shape != (3,) or not np.isfinite(origin).all()
            or spacing.shape not in ((), (3,)) or not np.isfinite(spacing).all() or np.any(spacing <= 0)):
        raise ValueError('invalid grid geometry')
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(mass),))
    if not np.all(dt > 0):
        raise ValueError('expected positive dt')
    active = valid & (mass > 0)
    index, inside, weight, _ = _stencil(position, active, origin, spacing, shape.astype(np.intp))
    grid_mass, momentum = _scatter(mass, velocity, index, weight, count)
    free = np.divide(momentum, grid_mass[..., None], out=np.zeros_like(momentum), where=held(grid_mass)[..., None])

    node_index, body_id, enabled = np.broadcast_arrays(node_index, body_id, enabled)
    slots = (len(mass), node_index.shape[-1])
    if node_index.dtype.kind not in 'iu' or body_id.dtype.kind not in 'iu' or enabled.dtype != np.bool_:
        raise TypeError('expected integer indices and boolean enabled')
    env, slot = np.nonzero(np.broadcast_to(enabled, slots))
    node, body = (np.broadcast_to(field, slots)[env, slot] for field in (node_index, body_id))
    if np.any((node < 0) | (node >= count) | (body < 0) | (body >= xpos.shape[1])):
        raise IndexError('enabled contact outside grid or body array')
    if np.unique(env * count + node.astype(np.intp)).size != len(node):
        raise ValueError('duplicate enabled grid node')
    point, normal = (np.broadcast_to(np.asarray(field, dtype=dtype), (*slots, 3))[env, slot]
                     for field in (point, normal))
    distance, friction = (np.broadcast_to(np.asarray(field, dtype=dtype), slots)[env, slot, None]
                          for field in (distance, friction))
    arm = point - xpos[env, body]
    wall = np.zeros((*slots, 3), dtype=dtype)
    wall[env, slot] = body_velocity[env, body] + np.cross(omega[env, body], arm)
    nodes = origin + np.stack(np.unravel_index(node, shape), axis=-1).astype(dtype) * spacing
    _, corrected, _, _ = mpm_grid_boundary(
        nodes[:, None], grid_mass[env, node, None], momentum[env, node, None], point[:, None],
        normal[:, None], wall[env, slot, None], distance, friction, True)
    grid_velocity = free.copy()
    grid_velocity[env, node] = corrected[:, 0]
    impulse = grid_mass[..., None] * (grid_velocity - free)
    reaction = -impulse[env, node]
    linear = np.zeros_like(xpos)
    angular = np.zeros_like(xpos)
    np.add.at(linear, (env, body), reaction)
    np.add.at(angular, (env, body), np.cross(arm, reaction))
    step = dt[:, None, None]
    rigid = maximal_free_motion.run(xpos, xquat, body_velocity, omega, body_mass, inertia,
                                    linear / step, angular / step, 0, dt, fixed=fixed)
    recovered = mpm_grid_to_particle(grid_velocity, index, weight, active, inside)
    advanced = mpm_particle_advection(position, recovered, dt, active)
    return CoupledStep(grid_mass, momentum, free, wall, grid_velocity, impulse, linear, angular,
                       rigid, recovered, advanced)
