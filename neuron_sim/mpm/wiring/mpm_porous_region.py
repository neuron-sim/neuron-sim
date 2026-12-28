"""Directional drag in moving porous boxes as a grid velocity term.

``Options(velocity_terms=(ops.Use('mpm_porous_region', center=..., half_extent=..., rotation=...,
region_velocity=..., drag=..., enabled=...),))``

It runs after the grid solve and the boundary, before the gather: grid nodes (``grid_position``)
inside a box lose relative velocity along the box axes, each speed divided by 1 + dt * drag. Each
environment row is sampled at its own time at the start of the step. The region tables are
(nenv, region, ...) or one table (region, ...) shared by every environment: center, half_extent,
region_velocity and drag (region, 3), rotation (region, 3, 3) with the box axes as columns, enabled
(region,) bool. The reaction on each region and the dissipated energy are not kept.

An environment whose grid state is not finite at an occupied node (a NaN or an Inf in its grid mass, node
position or velocity after the grid solve, or in the stencil weights of an active particle) is left as the grid
solve made it: it takes no drag, and the other environments step on.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _ports
from neuron_sim.mpm.wiring.advance import environment_table

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('center', 'half_extent', 'rotation', 'region_velocity', 'drag', 'enabled')
OPTIONAL = {}
READS = ('time',)


def _finite_rows(frame, momentum, active):
    """(env,) bool: the rows whose grid state the operator reads is finite (it refuses a row that is not)."""
    mass = frame.grid_mass
    occupied = mass > 0
    nodes = (np.isfinite(frame.grid_position).all(axis=-1) & np.isfinite(momentum).all(axis=-1)) | ~occupied
    weight = np.isfinite(frame.weight) | ~(np.asarray(active, bool)[..., None] & frame.neighbor_valid)
    return np.isfinite(mass).all(axis=1) & nodes.all(axis=1) & weight.all(axis=(1, 2))


def run(step, center, half_extent, rotation, region_velocity, drag, enabled):
    frame = step.frame
    nenv, dtype = len(frame.grid_mass), frame.grid_mass.dtype
    tables = [environment_table(value, nenv, dtype, ndim) for value, ndim in (
        (center, 3), (half_extent, 3), (rotation, 4), (region_velocity, 3), (drag, 3))]
    tables.append(environment_table(enabled, nenv, np.bool_, 2))
    momentum = frame.grid_mass[..., None] * step.velocity
    velocity = step.velocity.copy()
    finite = _finite_rows(frame, momentum, step.active)
    if step.device != 'reference':
        sizes = dict(nnode=step.nnode, nregion=tables[0].shape[1], nparticle=frame.node_index.shape[1],
                     nneighbor=frame.node_index.shape[2])
        result = _ports.call(
            'mpm_porous_region', step.device, nenv, sizes, frame.grid_position, frame.grid_mass, momentum, *tables,
            step.time, step.dt, frame.node_index, frame.weight, step.active, frame.neighbor_valid,
            grid_velocity=velocity)
        velocity[finite] = result.grid_velocity[finite]
        step.velocity = velocity
        return
    porous = ops.reference('mpm_porous_region')
    for row, time in enumerate(step.time):
        if not finite[row]:
            continue
        rows = slice(row, row + 1)
        _, velocity[rows], _, _, _, _ = porous(
            frame.grid_position[rows], frame.grid_mass[rows], momentum[rows], *(table[rows] for table in tables),
            time, step.dt, frame.node_index[rows], frame.weight[rows], step.active[rows],
            frame.neighbor_valid[rows])
    step.velocity = velocity
