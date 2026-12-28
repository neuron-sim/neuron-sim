"""Particle domains convected by F as the transfer: ``Options(transfer='mpm_convected_domain')``.

Each particle is the parallelepiped x + F H s, s in [-1, 1]^3, with H the added field
``reference_half_axes`` (reference half-axis columns, positive determinant; zero until given with
``Options(added=...)``, and a zero domain is not active). In place of the trilinear deposit, the
operator averages the quadratic stencils of its eight corners (up to 216 nodes: the model's
``mpm_nneighbor`` must be 216) and gives the stencil (``node_index``, ``neighbor_valid``, ``weight``,
``weight_gradient``), the grid mass and the grid momentum (velocities at the start of the step). The
active particles are those with a positive stencil sum (the operator's ``updated``). The stress
model, the force terms, the grid solve, the boundary, the velocity terms, ``mpm_grid_to_particle``,
the advection and the gradient stage (``mpm_deformation_update`` with the corner-averaged
``weight_gradient``) then run on that stencil. Grid geometry is read from ``grid_position`` per
environment. The corners, ``weight_sum`` and the operator's own force-free grid velocity and
advection are not kept; ``reference_half_axes`` is not advanced.
"""

from functools import partial

from neuron_sim import ops
from neuron_sim.mpm.wiring import _transfers

__all__ = ['CONSTANTS', 'DEPOSIT', 'NEIGHBORS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ()
OPTIONAL = {}
READS = ()
DEPOSIT = True
NEIGHBORS = 216

_FIELDS = ('node_index', 'neighbor_valid', 'weight', 'weight_gradient', 'grid_mass', 'grid_momentum')


def run(step):
    """Write the convected stencil, grid mass and momentum; set ``Step.active``."""
    frame = step.frame
    transfer = partial(ops.run, 'mpm_convected_domain', device=step.device)

    def call(row, rows):
        return transfer(frame.particle_position[rows], frame.particle_mass[rows], frame.particle_velocity[rows],
                        frame.particle_valid[rows], frame.reference_half_axes[rows], frame.deformation_gradient[rows],
                        *_transfers.geometry(step, row))

    result = _transfers.per_environment(step, call, (*_FIELDS, 'updated'))
    step.set(**{name: result[name].astype(getattr(frame, name).dtype, copy=False) for name in _FIELDS})
    step.active = step.moving = result['updated']
