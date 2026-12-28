"""Drag between SPH particles and the MPM grid before each step of the joined mpm-sph link.

The grid is formed from the MPM particles as the MPM step forms it at its start (one phase); each SPH particle
takes the trilinear stencil of that grid at its position. ``region`` (env, particle) marks the particles that
take drag. The particle impulses change the SPH ``vel`` of the valid particles with a positive mass; the grid
impulses, as velocity changes of the grid nodes, are gathered to the MPM particles by the MPM grid-particle
transfer and added to ``particle_velocity`` of the particles that have grid support. Environments whose grids
share an origin and a spacing go to the operator together.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined


def entry(sim, device, *, drag, region=True):
    frame = _joined.mpm_frame(sim, 'sph_mpm_drag', 'particle_position', 'particle_mass', 'particle_velocity',
                              'particle_valid', 'grid_position')
    fluid = sim.solver('sph').read('pos', 'vel', 'mass', 'valid')
    dtype = frame['particle_position'].dtype
    mass, valid = fluid['mass'].astype(dtype), fluid['valid']
    velocity = fluid['vel'].astype(dtype)
    momentum = np.where(valid[..., None], mass[..., None] * velocity, 0).astype(dtype)
    region = _joined.mask(region, mass.shape)
    dt = dtype.type(sim._model.opt.timestep)
    shape, groups = _joined.mpm_grids(sim, frame['grid_position'])
    particle = frame['particle_velocity'].copy()
    for rows, origin, spacing in groups:
        grid_mass, grid_momentum = _joined.mpm_grid(frame, rows, origin, spacing, shape)
        node, weight, mask = _joined.mpm_stencil(fluid['pos'][rows].astype(dtype), valid[rows], origin, spacing,
                                                 shape)
        result = ops.run('sph_mpm_drag', mass[rows], momentum[rows], grid_mass[..., None].astype(dtype),
                         grid_momentum[:, :, None].astype(dtype), node, weight.astype(dtype), valid[rows], mask,
                         region[rows], grid_mass[..., None] > 0, drag, dt, device=device)
        moving = valid[rows] & (mass[rows] > 0)
        impulse = np.asarray(_joined.output(result, 'particle_impulse'), dtype)
        scale = np.divide(1, mass[rows], out=np.zeros_like(mass[rows]), where=moving)
        velocity[rows] += scale[..., None] * impulse
        change = np.divide(np.asarray(_joined.output(result, 'grid_impulse'), dtype)[:, :, 0],
                           grid_mass[..., None], out=np.zeros_like(grid_momentum, dtype=dtype),
                           where=grid_mass[..., None] > 0)
        points = frame['particle_valid'][rows]
        node, weight, mask = _joined.mpm_stencil(frame['particle_position'][rows], points, origin, spacing, shape)
        particle[rows] += _joined.mpm_gather(change, node, weight, mask, points, np.zeros_like(particle[rows]),
                                             device)
    sim.solver('sph').write(vel=velocity.astype(fluid['vel'].dtype))
    sim.solver('mpm').write(particle_velocity=particle)
    return {'vel': velocity, 'particle_velocity': particle}
