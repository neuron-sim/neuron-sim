"""Quadratic APIC with periodic grid axes as the whole step:
``Options(transfer=ops.Use('mpm_periodic_transfer', periodic=(...)))``.

``periodic`` holds three flags, one per grid axis; a periodic axis wraps with period node count
times spacing, a bounded one truncates and renormalizes the stencil. The operator builds a 27-slot
quadratic stencil (the model's ``mpm_nneighbor`` must be 27), scatters mass and affine momentum
(the frame's ``affine``), fits each particle's velocity and affine velocity to the grid velocity
(no force, no gravity, no boundary plane), advects the particles it updates, wraps them along the
periodic axes and counts the wraps in the added field ``crossings`` (signed, per axis; stored as
int32, passed to the operator as int64). Grid geometry is read from ``grid_position`` per
environment. The stencil, the grid fields, the fitted velocity, ``affine``, the positions and
``crossings`` are committed as ``neuron_sim.mpm.wiring._transfers.commit`` says; F is not advanced.
The image offsets are not kept.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _transfers

__all__ = ['CONSTANTS', 'NEIGHBORS', 'OPTIONAL', 'READS', 'WHOLE', 'run']

CONSTANTS = ('periodic',)
OPTIONAL = {}
READS = ()
WHOLE = True
NEIGHBORS = 27

_FIELDS = ('node_index', 'neighbor_valid', 'weight', 'updated', 'grid_mass', 'grid_momentum', 'grid_velocity',
           'particle_velocity_new', 'particle_affine_new', 'particle_position', 'crossings')


def run(step, periodic):
    """Return the frame at the end of the step."""
    frame = step.frame
    transfer = partial(ops.run, 'mpm_periodic_transfer', device=step.device)
    periodic = np.asarray(periodic, dtype=bool)
    crossings = frame.crossings.astype(np.int64)

    def call(row, rows):
        return transfer(frame.particle_position[rows], frame.particle_mass[rows], frame.particle_velocity[rows],
                        frame.affine[rows], frame.particle_valid[rows], *_transfers.geometry(step, row), periodic,
                        step.dt, crossings[rows])

    result = _transfers.per_environment(step, call, _FIELDS)
    return _transfers.commit(step, result, result['updated'], affine=result['particle_affine_new'],
                             crossings=result['crossings'])
