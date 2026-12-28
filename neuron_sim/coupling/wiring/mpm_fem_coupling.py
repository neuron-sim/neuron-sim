"""Contact impulses between MPM grid nodes and FEM triangles before each step of the joined mpm-fem link.

``faces`` (triangle, 3) are outward-wound FEM nodes; ``face_index`` (node,) or (env, node) binds each grid node
of the MPM frame to one triangle (-1 for none) at ``barycentric`` (node, 3) or (env, node, 3). The grid is
formed from the particles as the MPM step forms it at its start, the FEM triangles are at the current FEM
positions. The FEM velocities the operator updates are written to the FEM state; the grid impulses, as velocity
changes of the grid nodes, are gathered to the particles by the MPM grid-particle transfer and added to
``particle_velocity`` of the particles that have grid support, so particles near no contact keep their velocity
(the operator's own particle velocities and advection are not used: the topics advance in the step). The FEM
``dt`` must be the model timestep, over which the impulses are formed.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined


def entry(sim, device, *, faces, face_index, barycentric, friction, distance):
    frame = _joined.mpm_frame(sim, 'mpm_fem_coupling', 'particle_position', 'particle_mass', 'particle_velocity',
                              'particle_valid', 'grid_position')
    solid = sim.solver('fem').read('position', 'velocity', 'inv_mass', 'fixed', 'dt')
    if np.any(solid['dt'] != solid['dt'].dtype.type(sim._model.opt.timestep)):
        raise ValueError('mpm_fem_coupling: the FEM dt must be the model timestep, by which MPM advances')
    dtype = frame['particle_position'].dtype
    nodes = frame['grid_position'].shape[:2]
    face_index = np.array(np.broadcast_to(face_index, nodes))
    barycentric = _joined.real(barycentric, (*nodes, 3), dtype)
    friction = _joined.real(friction, nodes, dtype)
    distance = _joined.real(distance, nodes, dtype)
    shape, groups = _joined.mpm_grids(sim, frame['grid_position'])
    particle = frame['particle_velocity'].copy()
    velocity = solid['velocity'].astype(dtype)
    for rows, origin, spacing in groups:
        mass, momentum = _joined.mpm_grid(frame, rows, origin, spacing, shape)
        grid = np.divide(momentum, mass[..., None], out=np.zeros_like(momentum), where=mass[..., None] > 0)
        valid = frame['particle_valid'][rows]
        node, weight, mask = _joined.mpm_stencil(frame['particle_position'][rows], valid, origin, spacing, shape)
        result = ops.run('mpm_fem_coupling', frame['grid_position'][rows], mass, grid, np.asarray(faces),
                         face_index[rows], barycentric[rows], solid['position'][rows].astype(dtype), velocity[rows],
                         solid['inv_mass'][rows].astype(dtype), solid['fixed'][rows], friction[rows], distance[rows],
                         frame['particle_position'][rows], node, weight, valid, mask,
                         dtype.type(sim._model.opt.timestep), device=device)
        change = np.divide(np.asarray(_joined.output(result, 'grid_impulse'), dtype), mass[..., None],
                           out=np.zeros_like(momentum, dtype=dtype), where=mass[..., None] > 0)
        particle[rows] += _joined.mpm_gather(change, node, weight, mask, valid, np.zeros_like(particle[rows]),
                                             device)
        velocity[rows] = _joined.output(result, 'fem_velocity')
    sim.solver('mpm').write(particle_velocity=particle)
    sim.solver('fem').write(velocity=velocity.astype(solid['velocity'].dtype))
    return {'particle_velocity': particle, 'fem_velocity': velocity}
