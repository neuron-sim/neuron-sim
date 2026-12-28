"""Affine body forces in moving boxes as a grid force term.

``Options(force_terms=(ops.Use('mpm_spatial_load', center=..., half_extent=..., region_velocity=...,
acceleration=..., gradient=..., region_material=..., enabled=...),))``

It runs after the stress stage, before the grid solve, on this step's stencil (``node_index``,
``weight``, ``neighbor_valid``). Each environment row is sampled at its own time at the start of the
step and its grid force is added to ``grid_force``, so the grid solve applies it over the step. The
region tables are (nenv, region, ...) or one table (region, ...) shared by every environment:
center, half_extent, region_velocity and acceleration (region, 3), gradient (region, 3, 3),
region_material (region,) int, -1 for every material, enabled (region,) bool. The material of a
particle is the frame's ``material_id`` when the frame carries it, else the constant ``material``
(a scalar or (nenv, nparticle) ints, default 0). The reaction impulse on each region is not kept.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _ports
from neuron_sim.mpm.wiring.advance import environment_table

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('center', 'half_extent', 'region_velocity', 'acceleration', 'gradient', 'region_material', 'enabled')
OPTIONAL = {'material': 0}
READS = ('time',)


def run(step, center, half_extent, region_velocity, acceleration, gradient, region_material, enabled,
        material=0):
    frame = step.frame
    nenv, dtype = len(frame.particle_mass), frame.particle_mass.dtype
    tables = [environment_table(value, nenv, dtype, ndim) for value, ndim in (
        (center, 3), (half_extent, 3), (region_velocity, 3), (acceleration, 3), (gradient, 4))]
    tables.append(environment_table(region_material, nenv, np.int32, 2))
    tables.append(environment_table(enabled, nenv, np.bool_, 2))
    material = getattr(frame, 'material_id', material)
    material = np.ascontiguousarray(np.broadcast_to(np.asarray(material, np.int32), frame.particle_mass.shape))
    if step.device != 'reference':
        sizes = dict(nparticle=material.shape[1], nneighbor=frame.node_index.shape[2], nnode=step.nnode,
                     nregion=tables[0].shape[1])
        result = _ports.call(
            'mpm_spatial_load', step.device, nenv, sizes, frame.particle_position, frame.particle_mass, material,
            step.active, frame.node_index, frame.weight, frame.neighbor_valid, frame.grid_momentum, *tables, step.time,
            step.dt, grid_force=step.force)
        step.force = step.force + result.grid_force
        return
    load = ops.reference('mpm_spatial_load')
    force = np.zeros_like(step.force)
    for row, time in enumerate(step.time):
        rows = slice(row, row + 1)
        _, grid_force, _, _, _ = load(
            frame.particle_position[rows], frame.particle_mass[rows], material[rows], step.active[rows],
            frame.node_index[rows], frame.weight[rows], frame.neighbor_valid[rows], frame.grid_momentum[rows],
            *(table[rows] for table in tables), time, step.dt)
        force[rows] = grid_force
    step.force = step.force + force
