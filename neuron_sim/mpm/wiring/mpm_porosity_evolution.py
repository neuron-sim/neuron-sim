"""Porous solid and pore fluid with Darcy drag as the grid solve:
``Options(grid_solve=ops.Use('mpm_porosity_evolution', reference_porosity=..., reference_permeability=...,
porosity_min=..., porosity_max=..., viscosity=...))``.

It runs after ``mpm_grid_update`` and gives the advance one grid velocity field per phase
(``Step.phases``). Material 0 of the added field ``material_id`` is the porous solid, material 1 the
pore fluid (another material is refused by the operator). The operator transfers the two phases to
the grid separately on this step's stencil (``node_index``, ``weight``, ``neighbor_valid``; masses and
velocities at the start of the step), takes the porosity of each solid particle from its volume ratio
(the frame's ``volume_ratio`` and ``reference_volume`` at the start of the step) and the permeability
from the porosity, and returns each phase's grid mass and momentum and the implicit Darcy drag impulse
between the phases at each node. Each phase then gets its free velocity from its momentum plus that
impulse (``mpm_grid_update``, with the node's force shared by mass and gravity,
:mod:`neuron_sim.mpm.wiring._phases`): both phases receive the same acceleration, so their relative
velocity, and with it the implicit drag impulse, is the same before and after the force. The boundary
then acts on each phase's field, each particle gathers from its own phase's field and its deformation
gradient follows that field. ``grid_velocity`` is the mass-weighted mean of the two fields
(``free_velocity`` the single field before the drag), ``impulse`` and ``reaction`` the sums of the
boundary on both. Written besides: ``porosity`` (added field; solid particles, 0 for the others).
Constants: ``reference_porosity`` (in (0, 1)), ``reference_permeability`` (m^2, > 0), ``porosity_min``
and ``porosity_max`` (0 < min <= max < 1), each scalar or (nenv, nparticle), and ``viscosity`` (fluid
viscosity, Pa s, scalar or (nenv, nnode)). The clipping flags, permeabilities, grid porosity, the
operator's own velocity and PIC velocity (drag without force) and its dissipation are not kept.
"""

from neuron_sim import ops
from neuron_sim.mpm.wiring import _phases
from neuron_sim.mpm.wiring.advance import Phases

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('reference_porosity', 'reference_permeability', 'porosity_min', 'porosity_max', 'viscosity')
OPTIONAL = {}
READS = ()


def run(step, reference_porosity, reference_permeability, porosity_min, porosity_max, viscosity):
    frame = step.frame
    material = frame.material_id
    result = ops.run(
        'mpm_porosity_evolution', frame.particle_mass, frame.particle_velocity, material, frame.node_index,
        frame.weight, step.nnode, frame.reference_volume, frame.volume_ratio, reference_porosity,
        reference_permeability, porosity_min, porosity_max, viscosity, step.dt, step.active, frame.neighbor_valid,
        device=step.device)
    porosity, mass, momentum, impulse = result[0], result[5], result[6], result[7]
    step.phases = Phases(material, mass, _phases.solve(step, mass, momentum + impulse))
    step.set(porosity=porosity)
