"""Quadratic APIC on a grid with periodic and bounded axes as the whole step:
``Options(transfer=ops.Use('mpm_mixed_boundary', periodic=(...)))``.

``periodic`` holds three flags, one per grid axis; a periodic axis wraps with period node count
times spacing, a bounded one truncates and renormalizes the stencil. The operator builds a 27-slot
quadratic stencil (the model's ``mpm_nneighbor`` must be 27), scatters mass and affine momentum
(the frame's ``affine``), samples the grid velocity and its gradient back (no force, no gravity,
no boundary plane), advects the particles it updates and wraps them along the periodic axes. Grid
geometry is read from ``grid_position`` per environment. The stencil, its ``weight_gradient``, the
grid fields, the sampled velocity, the affine velocity (``affine``) and the positions are committed
as ``neuron_sim.mpm.wiring._transfers.commit`` says; F is not advanced. ``weight_sum`` and the image
displacements are not kept.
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

_FIELDS = ('node_index', 'neighbor_valid', 'weight', 'weight_gradient', 'updated', 'grid_mass', 'grid_momentum',
           'grid_velocity', 'particle_velocity_new', 'particle_affine_new', 'particle_position')


def run(step, periodic):
    """Return the frame at the end of the step."""
    frame = step.frame
    transfer = partial(ops.run, 'mpm_mixed_boundary', device=step.device)
    periodic = np.asarray(periodic, dtype=bool)

    def call(row, rows):
        return transfer(frame.particle_position[rows], frame.particle_mass[rows], frame.particle_velocity[rows],
                        frame.affine[rows], frame.particle_valid[rows], *_transfers.geometry(step, row), periodic,
                        step.dt)

    result = _transfers.per_environment(step, call, _FIELDS)
    return _transfers.commit(step, result, result['updated'], affine=result['particle_affine_new'],
                             weight_gradient=result['weight_gradient'])
