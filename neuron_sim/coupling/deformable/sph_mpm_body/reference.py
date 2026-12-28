"""Joint SPH, quadratic PIC and rigid-body step."""

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.mpm.domain.mpm_grid_boundary.reference import mpm_grid_boundary
from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.static import held
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection
from neuron_sim.mpm.core.mpm_quadratic_transfer.reference import _stencil
from neuron_sim.coupling.mpm_rigid.mpm_rigid_coupling.reference import _scatter
from neuron_sim.sph.boundary.sph_boundary.reference import sph_boundary
from neuron_sim.sph.core.sph_cell_neighbors.reference import sph_cell_neighbors
from neuron_sim.sph.core.sph_fluid_step.reference import _poly6
from neuron_sim.coupling.deformable.sph_mpm_drag.reference import sph_mpm_drag
from neuron_sim.sph.core.sph_pair_pressure_force.reference import sph_pair_pressure_force
from neuron_sim.sph.core.sph_particle_step import sph_particle_step
from neuron_sim.sph.core.sph_viscosity.reference import sph_viscosity


def _fluid(pos, vel, mass, valid, origin, radius, rho0, stiffness, viscosity,
           point, sample_mass, enabled, owner, xpos, velocity, omega):
    count = pos.shape[1]
    neighbors = sph_cell_neighbors(pos, valid, origin, radius, radius, count * (count - 1) // 2)
    env, slot = np.nonzero(neighbors.pair_valid)
    ends = neighbors.pair[env, slot]
    density, gradient = _poly6(pos, mass, valid, radius, env, ends)
    slots = np.indices((count, point.shape[1])).reshape(2, -1).T
    pairs = np.broadcast_to(slots, (len(pos), *slots.shape))
    mask = valid[:, slots[:, 0]] & enabled[:, slots[:, 1]]
    _, density, pressure, normal, viscous, force, torque = sph_boundary(
        pos, vel, mass, density, valid, point, sample_mass, enabled, owner, xpos, velocity, omega,
        pairs, mask, radius, rho0, stiffness, viscosity)
    index = env[:, None], ends
    pair_force = sph_pair_pressure_force(mass[index], density[index], pressure[index], gradient,
                                         valid[index], neighbors.pair_valid[env, slot])
    _, _, internal = sph_viscosity(pos, vel, mass, density, radius, viscosity, valid,
                                   neighbors.pair, neighbors.pair_valid)
    np.add.at(internal, index, pair_force)
    return neighbors, density, pressure, internal, normal + viscous, force, torque


def _planes(nodes, mass, momentum, point, normal, enabled, owner, friction, distance, xpos, velocity, omega):
    corrected = momentum.copy()
    linear = np.zeros_like(xpos)
    angular = np.zeros_like(xpos)
    rows, ids = np.nonzero(held(mass))
    for plane in range(point.shape[1]):
        use = enabled[rows, plane]
        env, node = rows[use], ids[use]
        if not len(env):
            continue
        body = env, owner[env, plane]
        arm = nodes[node] - xpos[body]
        wall = velocity[body] + np.cross(omega[body], arm)
        updated, _, _, reaction = mpm_grid_boundary(
            nodes[node, None], mass[env, node, None], corrected[env, node, None],
            point[env, plane, None], normal[env, plane, None], wall[:, None],
            distance[env, plane, None], friction[env, plane, None], True)
        corrected[env, node] = updated[:, 0]
        np.add.at(linear, body, reaction[:, 0])
        np.add.at(angular, body, np.cross(arm, reaction[:, 0]))
    return corrected, linear, angular


def run(sph_pos, sph_vel, sph_mass, sph_valid, mpm_pos, mpm_vel, mpm_mass, mpm_valid, *,
        origin, spacing, grid_shape, smoothing_length, reference_density, pressure_coefficient,
        viscosity, drag, dt, xpos, xquat, velocity, omega, body_mass, inertia, body_id,
        boundary_local, boundary_mass, normal_local, boundary_valid, plane_enabled=True,
        friction=0, distance=0, fixed=False):
    """Take one step with no external forces. Return a dictionary, in sph_pos precision.

    Particle and body fields are (E,count), vectors append xyz. Each enabled
    (E,B) sample belongs to a local body_id. Its COM-relative point and outward
    plane normal rotate by the entry wxyz xquat. Zero sample mass disables SPH
    loading; plane_enabled, friction and distance broadcast to (E,B). Planes
    act in slot order, at occupied nodes; a node of mass at or below the
    smallest normal number of the dtype is empty (``mpm_grid_update.static.held``:
    no drag share, no plane contact, velocity 0). All impulses are world vectors;
    angular impulses are about entry COMs. dt is positive, scalar or (E,).

    Exchange uses incoming velocities and one MPM phase. Both walls see the
    exchanged momenta. Quadratic PIC normalizes surviving weights on clipped
    stencils; unsupported particles are frozen. Grid fields distinguish P2G,
    interface exchange (Drag), and final contact. Only the two boundary
    reactions enter rigid. Particle pos/vel and rigid are exit states.
    """
    dtype = sph_pos.dtype
    batch = len(sph_pos)
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 states')

    def active(pos, vel, mass, valid):
        if any(field.dtype != dtype for field in (pos, vel, mass)) or valid.dtype != np.bool_:
            raise TypeError('expected matching particle precision and boolean validity')
        if (mass.ndim != 2 or len(mass) != batch or valid.shape != mass.shape
                or pos.shape != (*mass.shape, 3) or vel.shape != pos.shape):
            raise ValueError('inconsistent particle axes')
        return valid & np.isfinite(mass) & (mass > 0)

    fluid = active(sph_pos, sph_vel, sph_mass, sph_valid)
    solid = active(mpm_pos, mpm_vel, mpm_mass, mpm_valid)
    origin, spacing, radius, dt, boundary_local, normal_local, boundary_mass, friction, distance = (
        np.asarray(value, dtype=dtype) for value in (origin, spacing, smoothing_length, dt, boundary_local,
                                                    normal_local, boundary_mass, friction, distance))
    shape = np.asarray(grid_shape)
    if (shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape <= 0)
            or origin.shape != (3,) or spacing.shape not in ((), (3,)) or not np.isfinite(spacing).all()
            or np.any(spacing <= 0) or not np.isfinite(dt).all() or np.any(dt <= 0)):
        raise ValueError('expected positive grid sizes, spacing and dt')
    dt = np.broadcast_to(dt, (batch,))
    step = dt[:, None, None]
    if (body_id.ndim != 2 or len(body_id) != batch or body_id.dtype.kind not in 'iu'
            or boundary_valid.dtype != np.bool_ or boundary_valid.shape != body_id.shape
            or boundary_local.shape != (*body_id.shape, 3) or normal_local.shape != boundary_local.shape
            or len(xpos) != batch or xpos.dtype != dtype):
        raise ValueError('inconsistent boundary or body fields')
    env, sample = np.nonzero(boundary_valid)
    owner = body_id[env, sample]
    if np.any((owner < 0) | (owner >= xpos.shape[1])):
        raise IndexError('boundary owner outside body array')
    body = env, owner
    point = np.zeros_like(boundary_local)
    normal = np.zeros_like(point)
    point[boundary_valid] = xpos[body] + _math.rotate(boundary_local[boundary_valid], xquat[body])
    planes = boundary_valid & np.asarray(plane_enabled, dtype=bool)
    normal[planes] = _math.rotate(normal_local[planes], xquat[np.nonzero(planes)[0], body_id[planes]])
    friction, distance = (np.broadcast_to(value, body_id.shape) for value in (friction, distance))
    if np.any(friction[planes] < 0) or np.any(distance[planes] < 0):
        raise ValueError('negative friction or distance')

    shape = shape.astype(np.intp)
    index, inside, weight, _ = _stencil(mpm_pos, solid, origin, spacing, shape)
    total = weight.sum(axis=-1, keepdims=True)
    np.divide(weight, total, out=weight, where=total > 0)
    supported = solid & (total[..., 0] > 0)
    mass, momentum = _scatter(mpm_mass, mpm_vel, index, weight, int(shape.prod()))
    link, mask, basis, _ = _stencil(sph_pos, fluid, origin, spacing, shape)
    incoming = np.zeros_like(sph_vel)
    incoming[fluid] = sph_mass[fluid, None] * sph_vel[fluid]
    exchange = sph_mpm_drag(sph_mass, incoming, mass[..., None], momentum[:, :, None], link, basis,
                            fluid, mask, fluid, held(mass)[..., None], drag, dt)
    exchanged = sph_vel.copy()
    exchanged[fluid] += exchange.particle_impulse[fluid] / sph_mass[fluid, None]
    neighbors, density, pressure, internal, wall_force, force, torque = _fluid(
        sph_pos, exchanged, sph_mass, fluid, origin, radius, reference_density, pressure_coefficient,
        viscosity, point, boundary_mass, boundary_valid, body_id, xpos, velocity, omega)
    new_pos, new_vel, _ = sph_particle_step(sph_pos, exchanged, sph_mass, internal + wall_force, 0, dt, fluid)

    nodes = origin + np.indices(shape, dtype=dtype).reshape(3, -1).T * spacing
    before = exchange.grid_momentum[:, :, 0]
    corrected, mpm_impulse, mpm_angular = _planes(nodes, mass, before, point, normal, planes, body_id,
                                                  friction, distance, xpos, velocity, omega)
    grid_vel = np.divide(corrected, mass[..., None], out=np.zeros_like(momentum), where=held(mass)[..., None])
    recovered = mpm_grid_to_particle(grid_vel, index, weight, supported, inside)
    recovered[~supported] = mpm_vel[~supported]
    advanced = mpm_particle_advection(mpm_pos, recovered, dt, supported)
    sph_impulse, sph_angular = force * step, torque * step
    impulse, angular = sph_impulse + mpm_impulse, sph_angular + mpm_angular
    body_force, body_torque = impulse / step, angular / step
    rigid = maximal_free_motion.run(xpos, xquat, velocity, omega, body_mass, inertia,
                                    body_force, body_torque, 0, dt, fixed=fixed)
    return dict(sph_pos=new_pos, sph_vel=new_vel, mpm_pos=advanced, mpm_vel=recovered, rigid=rigid,
                neighbors=neighbors, density=density, pressure=pressure, boundary_pos=point,
                sph_internal_force=internal, sph_boundary_impulse=wall_force * step, exchange=exchange,
                grid_mass=mass, grid_momentum=momentum, grid_velocity=grid_vel, grid_impulse=corrected - before,
                sph_body_impulse=sph_impulse, mpm_body_impulse=mpm_impulse, sph_angular_impulse=sph_angular,
                mpm_angular_impulse=mpm_angular, body_impulse=impulse, angular_impulse=angular,
                body_force=body_force, body_torque=body_torque)
