"""Finite-grid quadratic PIC as the whole step: ``Options(transfer='mpm_domain_transfer')``.

The operator rebuilds a 27-slot quadratic stencil for every particle (the model's
``mpm_nneighbor`` must be 27), renormalized over the nodes that survive at the grid edges, deposits
mass and momentum, samples the grid velocity back (no force, no gravity, no boundary plane) and
advects the particles it updates. Grid geometry is read from ``grid_position`` per environment.
The stencil, the grid fields, the sampled velocity and the advected positions are committed as
``neuron_sim.mpm.wiring._transfers.commit`` says; F is not advanced. ``weight_sum`` and ``status``
are not kept.
"""

from functools import partial

from neuron_sim import ops
from neuron_sim.mpm.wiring import _transfers

__all__ = ['CONSTANTS', 'NEIGHBORS', 'OPTIONAL', 'READS', 'WHOLE', 'run']

CONSTANTS = ()
OPTIONAL = {}
READS = ()
WHOLE = True
NEIGHBORS = 27

_FIELDS = ('node_index', 'neighbor_valid', 'weight', 'updated', 'grid_mass', 'grid_momentum', 'grid_velocity',
           'particle_velocity_new', 'particle_position')


def run(step):
    """Return the frame at the end of the step."""
    frame = step.frame
    transfer = partial(ops.run, 'mpm_domain_transfer', device=step.device)

    def call(row, rows):
        return transfer(frame.particle_position[rows], frame.particle_mass[rows], frame.particle_velocity[rows],
                        frame.particle_valid[rows], *_transfers.geometry(step, row), step.dt)

    result = _transfers.per_environment(step, call, _FIELDS)
    return _transfers.commit(step, result, result['updated'])
