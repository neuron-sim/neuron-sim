"""Kinetic energy limit after the gather as a particle velocity term.

``Options(particle_terms=(ops.Use('mpm_return_energy_limit', budget=...),))``

It runs after ``mpm_grid_to_particle``, before the advection: the internal kinetic energy of the
active particles of each environment and material is capped at ``budget`` by scaling their
velocities about the group's mean velocity. ``budget`` is (nenv, nmaterial) or (nmaterial,). The
material of a particle is the frame's ``material_id`` when the frame carries it, else the constant
``material`` (a scalar or (nenv, nparticle) ints, default 0). The limited velocity is advected and
committed as ``particle_velocity_new`` and ``particle_velocity``; the energy diagnostics are not kept.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring.advance import environment_table

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('budget',)
OPTIONAL = {'material': 0}
READS = ()


def run(step, budget, material=0):
    frame = step.frame
    mass = frame.particle_mass
    material = getattr(frame, 'material_id', material)
    material = np.ascontiguousarray(np.broadcast_to(np.asarray(material, np.int32), mass.shape))
    result = ops.run(
        'mpm_return_energy_limit', step.recovered, mass, material, step.active,
        environment_table(budget, len(mass), mass.dtype, 2), device=step.device)
    step.recovered = result.velocity
