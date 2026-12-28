"""One explicit quadratic PIC, axial cable and rigid anchor step."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.cable.core.cable_full_step import reference as cable_full_step
from neuron_sim.coupling.cable_rigid.cable_rigid_coupling import reference as cable_rigid_coupling
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.coupling.deformable.mpm_cable_exchange.reference import exchange
from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.static import held
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection
from neuron_sim.mpm.core.mpm_quadratic_transfer.reference import _stencil
from neuron_sim.coupling.mpm_rigid.mpm_rigid_coupling.reference import _scatter


class MpmCableBodyStep(NamedTuple):
    grid_mass: np.ndarray
    grid_momentum: np.ndarray
    free_velocity: np.ndarray
    sample_position: np.ndarray
    sample_velocity: np.ndarray
    material_velocity: np.ndarray
    sample_impulse: np.ndarray
    grid_impulse: np.ndarray
    node_impulse: np.ndarray
    grid_velocity: np.ndarray
    cable: cable_full_step.CableFullStep
    body_force: np.ndarray
    body_torque: np.ndarray
    body: maximal_free_motion.FreeMotionResult
    particle_velocity: np.ndarray
    particle_position: np.ndarray


def run(position, mass, velocity, valid, origin, spacing, grid_shape, dt, *,
        cable_position, cable_velocity, inv_mass, edges, rest_length, stiffness, damping,
        sample_edge, coordinate, axial_gain, transverse_gain, body_id, anchor, xpos, xquat,
        body_velocity, omega, body_mass, inertia, axial_limit=np.inf, transverse_limit=np.inf,
        sample_valid=True, fixed=False, body_fixed=False) -> MpmCableBodyStep:
    """Rebuild particle and segment stencils at the start of each step.

    Particle arrays use (env, particle[, xyz]); grid layout and zero extension
    follow mpm_quadratic_transfer. Samples on directed edges use fractions in
    [0, 1] and impulse gains (including dt) as in mpm_cable_exchange. Only the
    sample stencil is renormalized over occupied nodes. Grid momentum is pre-drag.
    A node of mass at or below the smallest normal number of the dtype is empty
    (``mpm_grid_update.static.held``): free velocity 0, no sample uses it.

    Cable arrays use (env, node[, xyz]). A body_id other than -1 binds a chain
    end at a COM-relative local anchor, overriding fixed and inv_mass. Bound
    mass belongs to the body. node_impulse is drag alone; cable.node_force
    includes axial loads, cable.reaction opposes constrained loads. Body loads
    are world forces and moments about initial COMs, even on fixed supports.
    """
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (mass, velocity, cable_position, cable_velocity, xpos)
    ):
        raise TypeError('expected matching float32 or float64 states')
    if (mass.ndim != 2 or valid.dtype != np.bool_ or valid.shape != mass.shape
            or position.shape != (*mass.shape, 3) or velocity.shape != position.shape
            or cable_position.ndim != 3 or cable_position.shape[-1] != 3 or cable_velocity.shape != cable_position.shape
            or len(cable_position) != len(mass) or len(xpos) != len(mass)):
        raise ValueError('inconsistent particle, cable or environment axes')
    shape = np.asarray(grid_shape)
    origin, spacing = np.asarray(origin, dtype=dtype), np.asarray(spacing, dtype=dtype)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 0):
        raise ValueError('expected three nonnegative grid sizes')
    count = int(shape[0]) * int(shape[1]) * int(shape[2])
    if (count > np.iinfo(np.int32).max or origin.shape != (3,) or not np.isfinite(origin).all()
            or spacing.shape not in ((), (3,)) or not np.isfinite(spacing).all() or np.any(spacing <= 0)):
        raise ValueError('invalid grid geometry')
    shape = shape.astype(np.intp)
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(mass),))
    if not np.all(np.isfinite(dt) & (dt > 0)):
        raise ValueError('expected positive finite dt')
    active = valid & (mass > 0)
    index, inside, weight, _ = _stencil(position, active, origin, spacing, shape)
    grid_mass, momentum = _scatter(mass, velocity, index, weight, count)
    free = np.divide(momentum, grid_mass[..., None], out=np.zeros_like(momentum), where=held(grid_mass)[..., None])

    owner = np.broadcast_to(body_id, cable_position.shape[:2])
    if owner.dtype.kind not in 'iu' or np.any(owner < -1) or np.any(owner >= xpos.shape[1]):
        raise ValueError('expected body indices or -1')
    env, node = np.nonzero(owner >= 0)
    body = env, owner[env, node]
    local = np.broadcast_to(np.asarray(anchor, dtype=dtype), cable_position.shape)
    arm = _math.rotate(local[env, node], xquat[body])
    points, speeds = cable_position.copy(), cable_velocity.copy()
    points[env, node] = xpos[body] + arm
    speeds[env, node] = body_velocity[body] + np.cross(omega[body], arm)
    start, end = edges[sample_edge].T
    sample_shape = (len(mass), len(sample_edge))
    fraction = np.broadcast_to(np.asarray(coordinate, dtype=dtype), sample_shape)[..., None]
    samples = points[:, start] + fraction * (points[:, end] - points[:, start])
    enabled = np.broadcast_to(sample_valid, sample_shape)
    address, live, basis, _ = _stencil(samples, enabled, origin, spacing, shape)
    drag = exchange(points, speeds, inv_mass, edges, sample_edge, coordinate, grid_mass, free,
                    address, basis, live, axial_gain, transverse_gain, axial_limit, transverse_limit,
                    fixed=True, sample_valid=enabled)
    coupled = cable_rigid_coupling.run(
        points, speeds, inv_mass, edges, rest_length, stiffness, damping, points, 0,
        drag.node_impulse / dt[:, None, None], owner, local, xpos, xquat, body_velocity, omega,
        body_mass, inertia, 0, 0, 0, dt, fixed=fixed, body_fixed=body_fixed)
    recovered = mpm_grid_to_particle(drag.grid_velocity, index, weight, active, inside)
    advanced = mpm_particle_advection(position, recovered, dt, active)
    return MpmCableBodyStep(grid_mass, momentum, free, drag.sample_position, drag.sample_velocity,
                            drag.material_velocity, drag.sample_impulse, drag.grid_impulse, drag.node_impulse,
                            drag.grid_velocity, *coupled, recovered, advanced)
