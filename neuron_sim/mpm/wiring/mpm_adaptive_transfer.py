"""Adaptive PIC/FLIP gather and advection: ``Options(transfer='mpm_adaptive_transfer')``.

It keeps the deposit, the stress, the grid solve and the boundary, and replaces the gather and the
advection, as ``mpm_flip_transfer`` does, with a FLIP ratio chosen per particle from how coherent
the grid change is (constants ``flip_min`` and ``flip_max``, scalar or (nenv, nparticle); 0 and 1
when not given). The grid change is the final grid velocity (after the boundary and the velocity
terms) minus this step's particle-to-grid velocity (grid momentum / mass, no force). The blended
velocity is committed as ``particle_velocity_new`` and ``particle_velocity`` of the updated
particles, which the operator advects; the others keep their velocity and position. With
``particle_terms`` they act on the blended velocity and the updated particles are advected with the
result by ``mpm_particle_advection``, the advection the operator itself applies. The gradient stage
is unchanged. The ratios, the interpolants and ``kinetic_delta`` are not kept.
"""

from functools import partial

import numpy as np

from neuron_sim.mpm.wiring import _ports

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ()
OPTIONAL = {'flip_min': 0., 'flip_max': 1.}
READS = ()


def run(step, flip_min, flip_max):
    step.gather = partial(_gather, flip_min=flip_min, flip_max=flip_max)


def _gather(step, flip_min, flip_max):
    """The blended velocity; sets ``Step.moving`` and ``Step.position`` from the operator."""
    frame = step.frame
    before = _ports.grid_update(step, frame.grid_mass, frame.grid_momentum)
    result = _ports.stage(
        step, 'mpm_adaptive_transfer', (
            frame.particle_position, frame.particle_mass, frame.particle_velocity, frame.node_index, frame.weight,
            step.active, frame.neighbor_valid, np.zeros_like(step.active), frame.grid_mass, before, step.velocity,
            step.dt, flip_min, flip_max),
        velocity=frame.particle_velocity, position=frame.particle_position, updated=step.active)
    step.moving, step.position = result.updated, result.position
    return result.velocity
