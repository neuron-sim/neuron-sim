"""Two materials with Coulomb contact on the grid as the grid solve:
``Options(grid_solve=ops.Use('mpm_multimaterial', normal=..., friction=...))``.

It runs after ``mpm_grid_update`` and gives the advance one grid velocity field per material
(``Step.phases``). The material of a particle is the added field ``material_id``, 0 or 1 (another
material on the grid is refused by the operator). The operator transfers the two materials to the
grid separately on this step's stencil (``node_index``, ``weight``, ``neighbor_valid``; masses and
velocities at the start of the step) and returns their grid mass and momentum and the inelastic
Coulomb contact impulse where both meet and approach along ``normal``. Each material then gets its
free velocity from its momentum plus that impulse (``mpm_grid_update``, with the node's force shared
by mass and gravity, :mod:`neuron_sim.mpm.wiring._phases`): both materials receive the same
acceleration, so the impulse computed before the force is the impulse after it. The boundary then
acts on each material's field, each particle gathers from its own material's field and its
deformation gradient follows that field. ``grid_velocity`` is the mass-weighted mean of the two
fields (``free_velocity`` the single field before the contact), ``impulse`` and ``reaction`` the sums
of the boundary on both. Constants: ``normal`` (contact normal from material 0 to 1 at each node,
(nnode, 3) or (nenv, nnode, 3); zero disables the contact there) and ``friction`` (nonnegative,
scalar or (nenv, nnode)). The operator's own corrected velocity and PIC velocity (contact without
force) and the per-material grid fields are not kept.
"""

import numpy as np

from neuron_sim.mpm.wiring import _phases, _ports
from neuron_sim.mpm.wiring.advance import Phases, environment_table

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('normal', 'friction')
OPTIONAL = {}
READS = ()


def run(step, normal, friction):
    frame = step.frame
    dtype, nenv = frame.particle_mass.dtype, len(frame.particle_mass)
    material = frame.material_id
    grid = (nenv, step.nnode, 2)
    mass, momentum, impulse, _, _ = _ports.stage(
        step, 'mpm_multimaterial', (
            frame.particle_mass, frame.particle_velocity, material, frame.node_index, frame.weight,
            environment_table(normal, nenv, dtype, 3), np.asarray(friction, dtype), step.active, frame.neighbor_valid),
        grid_mass=(grid, dtype), momentum=((*grid, 3), dtype), impulse=((*grid, 3), dtype))
    step.phases = Phases(material, mass, _phases.solve(step, mass, momentum + impulse))
