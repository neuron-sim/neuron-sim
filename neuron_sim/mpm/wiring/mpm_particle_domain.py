"""Finite particle boxes (GIMP) as the transfer: ``Options(transfer='mpm_particle_domain')``.

Each particle is the box x + w s, s in [-1, 1]^3, with w the added field ``half_width`` (physical
half widths per axis; 0, the point limit, gives the trilinear hats). In place of the trilinear
deposit, the operator integrates the hat functions and their derivatives over each box's cells
(the box clipped to the grid) and gives the stencil (``node_index``, ``neighbor_valid``,
``weight``, ``weight_gradient``; padded to the model's ``mpm_nneighbor`` slots, which must hold
the widest box), the grid mass and the grid momentum. The stress model, the force terms, the grid
solve, the boundary and the velocity terms then run on that stencil: the stress model's force
-V0 tau grad N is the operator's -volume * Cauchy stress @ grad N. At the gather the operator
samples the final grid velocity over each box; the gradient stage advances F with the box
gradients. The active particles are those whose box has a slot (valid, positive mass, inside the
grid). Grid geometry is read from ``grid_position`` per environment. ``half_width`` is not
advanced.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _transfers

__all__ = ['CONSTANTS', 'DEPOSIT', 'NEIGHBORS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ()
OPTIONAL = {}
READS = ()
DEPOSIT = True
NEIGHBORS = None


def _call(step, row, grid_velocity):
    """The operator on environment ``row`` with zero stress and the given grid velocity."""
    frame = step.frame
    rows = slice(row, row + 1)
    volume = frame.reference_volume[rows] * frame.volume_ratio[rows]
    return ops.run(
        'mpm_particle_domain', frame.particle_position[rows], frame.half_width[rows], frame.particle_mass[rows],
        frame.particle_velocity[rows], np.ascontiguousarray(volume), np.zeros_like(frame.deformation_gradient[rows]),
        frame.particle_valid[rows], *_transfers.geometry(step, row), grid_velocity, device=step.device)


def run(step):
    """Write the box stencil, grid mass and momentum; set ``Step.active`` and the gather."""
    frame = step.frame
    nneighbor = frame.node_index.shape[-1]
    index = np.full(frame.node_index.shape, -1, frame.node_index.dtype)
    inside = np.zeros(frame.neighbor_valid.shape, bool)
    weight = np.zeros_like(frame.weight)
    gradient = np.zeros_like(frame.weight_gradient)
    mass, momentum = np.zeros_like(frame.grid_mass), np.zeros_like(frame.grid_momentum)
    for row in range(len(mass)):
        result = _call(step, row, np.zeros_like(frame.grid_momentum[row:row + 1]))
        width = result.node_index.shape[-1]
        if width > nneighbor:
            raise ValueError(f'mpm_particle_domain: a particle box touches {width} nodes; the model declares '
                             f'mpm_nneighbor = {nneighbor}')
        index[row, :, :width] = result.node_index[0]
        inside[row, :, :width] = result.neighbor_valid[0]
        weight[row, :, :width] = result.weight[0]
        gradient[row, :, :width] = result.weight_gradient[0]
        mass[row], momentum[row] = result.grid_mass[0], result.grid_momentum[0]
    step.set(node_index=index, neighbor_valid=inside, weight=weight, weight_gradient=gradient, grid_mass=mass,
             grid_momentum=momentum)
    step.active = step.moving = inside.any(axis=-1)
    step.gather = _gather


def _gather(step):
    """Velocity of each active particle sampled from the final grid velocity over its box."""
    velocity = np.zeros_like(step.frame.particle_velocity)
    for row in range(len(velocity)):
        velocity[row] = _call(step, row, np.ascontiguousarray(step.velocity[row:row + 1])).particle_velocity_new[0]
    return velocity
