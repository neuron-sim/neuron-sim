"""Force-free PIC on a sparse table of active grid nodes as the whole step:
``Options(transfer=ops.Use('mpm_active_grid', capacity=...))``.

The stencil is the finite-grid quadratic one of ``mpm_domain_transfer`` (27 slots: the model's
``mpm_nneighbor`` must be 27; weights renormalized over the nodes that survive at the grid edges).
The operator compacts the touched (material, node) pairs of
each environment into a table of ``capacity`` rows in first particle and slot order (``material_id``
keeps materials on separate rows: each material moves with its own grid velocity), deposits mass
and momentum on the rows, samples each particle's velocity from its rows (no force, no gravity, no
boundary plane) and marks the rows of the previous step's table that are no longer touched; a
table that needs more than ``capacity`` rows is refused. ``mpm_particle_advection`` then moves the
particles that have a live slot with that velocity. The table is kept as added state:
``active_key`` (material and node of each row), ``active_count`` (live rows) and
``active_revoked`` (rows of the previous table no longer touched). The dense grid fields are the
rows' mass and momentum summed at their nodes over the materials, with the velocity
momentum / mass on nodes with mass. Committed as ``neuron_sim.mpm.wiring._transfers.commit`` says:
the stencil (dense node indices), the grid fields, the velocity and the positions; F is not
advanced. The table's own mass, momentum, velocity and slot rows are not kept.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _transfers

__all__ = ['CONSTANTS', 'NEIGHBORS', 'OPTIONAL', 'READS', 'WHOLE', 'run']

CONSTANTS = ('capacity',)
OPTIONAL = {}
READS = ()
WHOLE = True
NEIGHBORS = 27

_STENCIL = ('node_index', 'neighbor_valid', 'weight')


def _previous(frame):
    """The previous step's table as the operator's ``ActiveGrid`` (only keys and counts are read)."""
    table = ops.reference('mpm_active_grid', 'ActiveGrid')
    return table(*(None,) * len(table._fields))._replace(
        node_key=frame.active_key.astype(np.int64), count=frame.active_count.astype(np.int64))


def _dense(result, nnode, shape):
    """Grid mass, momentum and velocity per dense node from the live rows of the table."""
    env, row = np.nonzero(np.arange(result.node_key.shape[1]) < result.count[:, None])
    node = env, np.ravel_multi_index(tuple(result.node_key[env, row, 1:].T), shape)
    mass = np.zeros((len(result.count), nnode), result.grid_mass.dtype)
    momentum = np.zeros((*mass.shape, 3), mass.dtype)
    np.add.at(mass, node, result.grid_mass[env, row])
    np.add.at(momentum, node, result.grid_momentum[env, row])
    velocity = np.zeros_like(momentum)
    np.divide(momentum, mass[..., None], out=velocity, where=mass[..., None] > 0)
    return mass, momentum, velocity


def run(step, capacity):
    """Return the frame at the end of the step."""
    frame = step.frame
    domain = partial(ops.run, 'mpm_domain_transfer', device=step.device)

    def call(row, rows):
        return domain(frame.particle_position[rows], frame.particle_mass[rows], frame.particle_velocity[rows],
                      frame.particle_valid[rows], *_transfers.geometry(step, row), step.dt)

    stencil = _transfers.per_environment(step, call, _STENCIL)
    shape = tuple(int(size) for size in step.layout.grid_shape)
    coord = np.stack(np.unravel_index(stencil['node_index'].clip(min=0), shape), axis=-1)
    result = ops.run(
        'mpm_active_grid', frame.particle_mass, frame.particle_velocity, frame.material_id, coord, stencil['weight'],
        frame.particle_valid, stencil['neighbor_valid'], int(capacity), _previous(frame), device=step.device)
    moving = (result.node_index >= 0).any(axis=-1)
    stencil['grid_mass'], stencil['grid_momentum'], stencil['grid_velocity'] = _dense(result, step.nnode, shape)
    stencil['particle_velocity_new'] = result.particle_velocity_new
    stencil['particle_position'] = ops.reference('mpm_particle_advection')(
        frame.particle_position, result.particle_velocity_new, step.dt, moving)
    return _transfers.commit(step, stencil, moving, active_key=result.node_key, active_count=result.count,
                             active_revoked=result.revoked)
