"""Heat from plastic work as a term after the plastic stress model.

``Options(stress=ops.Use('mpm_deviatoric_plasticity', ...),
force_terms=(ops.Use('mpm_plastic_heat', heat_fraction=..., specific_heat=...),))``

It runs after the stress stage, before the grid solve, and only with ``mpm_deviatoric_plasticity``
as the stress model (attach refuses it otherwise). The plastic work V max(0, stress : delta
plastic strain) of this step, with the step's ``stress``, the added field ``plastic_strain`` before
and after the return and the volume V0 J at the start of the step, is turned into heat
(``heat_fraction`` of it) and spread over this step's stencil (``node_index``, ``weight``,
``neighbor_valid``) in proportion to the heat capacities. The operator works on the total energy
E = m u of the added field ``specific_energy`` (J/kg); particles without mass keep theirs. Constants:
``heat_fraction`` (in [0, 1]) and ``specific_heat`` (c), scalars or (nenv, nparticle). The grid
fields, the dissipation and the particle temperature are not kept. Forces are not changed.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _thermal

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('heat_fraction', 'specific_heat')
OPTIONAL = {}
READS = ()


def run(step, heat_fraction, specific_heat):
    frame = step.frame
    mass, energy = frame.particle_mass, frame.specific_energy
    result = ops.run(
        'mpm_plastic_heat', step.start('plastic_strain'), frame.plastic_strain, frame.stress,
        frame.reference_volume * frame.volume_ratio, heat_fraction, mass, _thermal.per_particle(specific_heat, mass),
        mass * energy, step.active, frame.node_index, frame.weight, frame.neighbor_valid,
        np.asarray(step.layout.grid_shape, np.int64), device=step.device)
    step.set(specific_energy=np.divide(result.particle_energy, mass, out=energy.copy(), where=mass > 0))
