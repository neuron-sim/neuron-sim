"""PIC/FLIP gather and advection: ``Options(transfer=ops.Use('mpm_flip_transfer', flip_ratio=...))``.

It keeps the deposit, the stress, the grid solve and the boundary, and replaces the gather and the
advection. The operator interpolates the final grid velocity (after the boundary and the velocity
terms) and its change since this step's particle-to-grid transfer (grid momentum / mass, no force),
blends the PIC velocity with the particle's velocity at the start of the step plus that change by
``flip_ratio`` (0 is PIC, 1 is FLIP; scalar or (nenv, nparticle)) and advects the particles it
updates with the blended velocity. The blended velocity is committed as ``particle_velocity_new``
and ``particle_velocity`` of the updated particles; the others keep their velocity and position. With
``particle_terms`` they act on the blended velocity and the updated particles are advected with the
result by ``mpm_particle_advection``, the advection the operator itself applies. The gradient stage is
unchanged. The interpolants and the grid change are not kept.
"""

from functools import partial

import numpy as np

from neuron_sim.mpm.wiring import _ports

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('flip_ratio',)
OPTIONAL = {}
READS = ()


def run(step, flip_ratio):
    step.gather = partial(_gather, flip_ratio=flip_ratio)


def _gather(step, flip_ratio):
    """The blended velocity; sets ``Step.moving`` and ``Step.position`` from the operator."""
    frame = step.frame
    before = _ports.grid_update(step, frame.grid_mass, frame.grid_momentum)
    result = _ports.stage(
        step, 'mpm_flip_transfer', (
            frame.particle_position, frame.particle_velocity, frame.node_index, frame.weight, step.active,
            frame.neighbor_valid, np.zeros_like(step.active), frame.grid_mass, before, step.velocity, flip_ratio,
            step.dt),
        velocity=frame.particle_velocity, position=frame.particle_position, updated=step.active)
    step.moving, step.position = result.updated, result.position
    return result.velocity
