"""A fixed-size quadratic APIC grid window that follows the particles, as the whole step:
``Options(transfer='mpm_grid_recenter')``.

The grid of ``grid_position`` is the window at cell (0, 0, 0) of an unbounded lattice anchored at its
node (0, 0, 0); the added field ``origin_cell`` (per environment, stored as int32, passed to the
operator as int64) is the lattice cell of the window's first node. The operator moves the window to
the nearest position that holds the 27-node quadratic stencils of every active particle (the model's
``mpm_nneighbor`` must be 27; it refuses particles that do not fit), deposits mass and affine
momentum (``affine``) and fits each particle's velocity and affine velocity to the grid velocity
(no force, no gravity, no boundary plane); it does not advect. ``mpm_particle_advection`` then
moves the active particles (valid, positive mass) with that velocity, as the advance's advection
stage does. Committed as ``neuron_sim.mpm.wiring._transfers.commit`` says: the stencil (window
nodes), the grid fields, the velocity, ``affine``, the positions and ``origin_cell``; F is not
advanced. ``grid_position`` is not moved: the window's nodes are ``grid_position + origin_cell *
spacing``. The window bounds and shift are not kept.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _transfers

__all__ = ['CONSTANTS', 'NEIGHBORS', 'OPTIONAL', 'READS', 'WHOLE', 'run']

CONSTANTS = ()
OPTIONAL = {}
READS = ()
WHOLE = True
NEIGHBORS = 27

_FIELDS = ('origin_cell', 'node_index', 'neighbor_valid', 'weight', 'grid_mass', 'grid_momentum', 'grid_velocity',
           'particle_velocity_new', 'affine_new')


def run(step):
    """Return the frame at the end of the step."""
    frame = step.frame
    transfer = partial(ops.run, 'mpm_grid_recenter', device=step.device)
    cell = frame.origin_cell.astype(np.int64)

    def call(row, rows):
        return transfer(frame.particle_position[rows], frame.particle_mass[rows], frame.particle_velocity[rows],
                        frame.affine[rows], frame.particle_valid[rows], *_transfers.geometry(step, row), {},
                        cell[rows])

    result = _transfers.per_environment(step, call, _FIELDS)
    active = frame.particle_valid & (frame.particle_mass > 0)
    result['particle_position'] = ops.reference('mpm_particle_advection')(
        frame.particle_position, result['particle_velocity_new'], step.dt, active)
    return _transfers.commit(step, result, active, affine=result['affine_new'], origin_cell=result['origin_cell'])
