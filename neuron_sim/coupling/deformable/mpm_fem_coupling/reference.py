"""Explicit impulse exchange between MPM nodes and bound FEM triangles."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.static import held
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection


class MpmFemCoupling(NamedTuple):
    boundary_position: np.ndarray
    normal: np.ndarray
    boundary_velocity: np.ndarray
    boundary_inv_mass: np.ndarray
    effective_mass: np.ndarray
    grid_impulse: np.ndarray
    grid_velocity: np.ndarray
    fem_impulse: np.ndarray
    fem_position: np.ndarray
    fem_velocity: np.ndarray
    particle_velocity: np.ndarray
    particle_position: np.ndarray


def mpm_fem_coupling(grid_position, grid_mass, grid_velocity, faces, face_index, barycentric,
                     fem_position, fem_velocity, inv_mass, fixed, friction, distance,
                     particle_position, node_index, weight, particle_valid, neighbor_valid, dt) -> MpmFemCoupling:
    """Exchange once from a common pre-impulse snapshot, then advect with new velocities.

    Grid scalars broadcast to (env, grid) and vectors append xyz. Each face_index
    selects one outward-wound row of faces (face, 3) or -1 for no binding.
    Barycentric triples in face order sum to one. Geometry and boundary inverse
    mass are pre-step; effective_mass includes the grid and is zero for empty
    nodes or collapsed/unbound faces. A node of mass at or below the smallest
    normal number of the dtype is empty (``mpm_grid_update.static.held``: its
    inverse mass overflows). Signed gaps <= distance are in range.

    FEM scalars broadcast to (env, node). Fixed nodes contribute prescribed
    velocity and receive reported impulses but retain their state. PIC uses
    mpm_grid_to_particle slots; dt is scalar or (env,) in seconds.
    """
    dtype = grid_velocity.dtype
    shape = grid_mass.shape
    if len(shape) != 2 or grid_velocity.shape != (*shape, 3):
        raise ValueError('expected grid mass (env, grid) and velocity (env, grid, 3)')
    if fem_position.ndim != 3 or fem_position.shape != fem_velocity.shape or fem_position.shape[::2] != (shape[0], 3):
        raise ValueError('expected FEM states (env, node, 3)')
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (grid_mass, fem_position, fem_velocity, particle_position, weight)
    ):
        raise TypeError('states and PIC weights must share a float32 or float64 dtype')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= fem_position.shape[1]):
        raise IndexError('face node outside FEM mesh')
    face_index = np.broadcast_to(face_index, shape)
    if face_index.dtype.kind not in 'iu' or np.any(face_index < -1) or np.any(face_index >= len(faces)):
        raise ValueError('expected face indices or -1')
    grid_position, barycentric = (
        np.broadcast_to(np.asarray(field, dtype=dtype), (*shape, 3)) for field in (grid_position, barycentric)
    )
    friction, distance = (np.broadcast_to(np.asarray(field, dtype=dtype), shape) for field in (friction, distance))
    fixed = np.broadcast_to(fixed, fem_position.shape[:2])
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')
    mobility = np.where(fixed, 0, np.asarray(inv_mass, dtype=dtype))
    env, grid = np.nonzero(face_index >= 0)
    nodes = faces[face_index[env, grid]]
    coeff = barycentric[env, grid]
    if not np.all(np.abs(coeff.sum(axis=1) - 1) <= 8 * np.finfo(dtype).eps) or np.any(coeff < 0):
        raise ValueError('expected nonnegative barycentric weights summing to one')
    if np.any(friction[env, grid] < 0) or np.any(mobility < 0):
        raise ValueError('negative friction or inverse mass')

    triangle = fem_position[env[:, None], nodes]
    area = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    length = np.linalg.norm(area, axis=1)
    normal = np.zeros_like(grid_velocity)
    point = np.zeros_like(grid_velocity)
    wall = np.zeros_like(grid_velocity)
    inverse = np.zeros_like(grid_mass)
    normal[env, grid] = np.divide(area, length[:, None], out=np.zeros_like(area), where=length[:, None] > 0)
    point[env, grid] = (coeff[..., None] * triangle).sum(axis=1)
    wall[env, grid] = (coeff[..., None] * fem_velocity[env[:, None], nodes]).sum(axis=1)
    inverse[env, grid] = (coeff**2 * mobility[env[:, None], nodes]).sum(axis=1)

    occupied = held(grid_mass)
    velocity = np.where(occupied[..., None], grid_velocity, 0)
    effective = np.zeros_like(grid_mass)
    usable = occupied[env, grid] & (length > 0)
    env, grid = env[usable], grid[usable]
    effective[env, grid] = 1 / (1 / grid_mass[env, grid] + inverse[env, grid])
    axis = normal[env, grid]
    gap = ((grid_position[env, grid] - point[env, grid]) * axis).sum(axis=1)
    relative = velocity[env, grid] - wall[env, grid]
    inward = -(relative * axis).sum(axis=1)
    hit = (gap <= distance[env, grid]) & (inward > 0)
    env, grid = env[hit], grid[hit]
    axis, inward = axis[hit], inward[hit]
    tangent = relative[hit] + inward[:, None] * axis
    speed = np.linalg.norm(tangent, axis=1)
    loss = np.minimum(speed, friction[env, grid] * inward)
    fraction = np.divide(loss, speed, out=np.zeros_like(speed), where=speed > 0)
    impulse = np.zeros_like(grid_velocity)
    impulse[env, grid] = effective[env, grid, None] * (inward[:, None] * axis - fraction[:, None] * tangent)
    velocity[env, grid] += impulse[env, grid] / grid_mass[env, grid, None]

    reaction = np.zeros_like(fem_velocity)
    loads = -barycentric[env, grid, :, None] * impulse[env, grid, None, :]
    np.add.at(reaction, (env[:, None], faces[face_index[env, grid]]), loads)
    next_velocity = fem_velocity.copy()
    next_velocity[~fixed] += (mobility[..., None] * reaction)[~fixed]
    next_position = fem_position.copy()
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (shape[0],))
    next_position[~fixed] += (step[:, None, None] * next_velocity)[~fixed]
    pic = mpm_grid_to_particle(velocity, node_index, weight, particle_valid, neighbor_valid)
    position = mpm_particle_advection(particle_position, pic, step, particle_valid)
    return MpmFemCoupling(point, normal, wall, inverse, effective, impulse, velocity, reaction,
                          next_position, next_velocity, pic, position)
