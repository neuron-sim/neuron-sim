"""Solid and liquid stress from the enthalpy as the MPM stress model:
``Options(stress=ops.Use('mpm_phase_stress', ...))``.

It takes the place of ``mpm_stress_scatter``. The liquid fraction comes from the added field
``enthalpy`` (total particle enthalpy, J) with ``particle_mass`` and the phase constants. The solid
part is elastic about the solidification gradient kept in the added fields ``reference_gradient`` and
``has_reference``, with ``bulk_modulus`` and ``shear_modulus`` of the frame; the liquid part is viscous
(``viscosity`` of the frame) plus the bulk constant ``liquid_bulk``. F is the frame's
``deformation_gradient`` at the start of the step; the velocity gradient comes from this step's
particle-to-grid transfer, grid velocity = momentum / mass (``mpm_grid_update`` with no force and no
gravity) differentiated on the step's stencil (``mpm_deformation_update``). Constants:
``specific_heat``, ``solidus``, ``liquidus`` and ``latent_heat`` (per mass) and ``liquid_bulk``,
scalars or (nenv, nparticle). Written: ``grid_force``, ``slot_force``, ``stress`` (Cauchy),
``pressure``, ``material_valid`` (the operator's valid particles), the added fields
``reference_gradient``, ``has_reference`` and ``liquid_fraction``; ``piola`` and ``tau`` stay zero.
Enthalpy is not changed: a heat term (``Options(terms=...)``) advances it.
"""

from neuron_sim.mpm.wiring import _ports

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('specific_heat', 'solidus', 'liquidus', 'latent_heat', 'liquid_bulk')
OPTIONAL = {}
READS = ()


def run(step, specific_heat, solidus, liquidus, latent_heat, liquid_bulk):
    """Return ``(piola, tau, slot_force, grid_force, material_valid)`` of the stress stage."""
    frame = step.frame
    velocity = _ports.grid_update(step, frame.grid_mass, frame.grid_momentum)
    gradient = _ports.stage(
        step, 'mpm_deformation_update', (velocity, frame.node_index, frame.weight_gradient, frame.deformation_gradient,
                                         step.dt, step.active, frame.neighbor_valid),
        velocity_gradient=frame.deformation_gradient)[0]
    result = _ports.stage(
        step, 'mpm_phase_stress', (
            frame.particle_mass, specific_heat, solidus, liquidus, latent_heat, frame.enthalpy,
            frame.deformation_gradient, gradient, frame.reference_gradient, frame.has_reference,
            frame.reference_volume, frame.bulk_modulus, frame.shear_modulus, liquid_bulk, frame.viscosity,
            frame.node_index, frame.weight_gradient, step.active, frame.neighbor_valid), (step.nnode,),
        stress=frame.stress, pressure=frame.pressure, reference_gradient=frame.reference_gradient,
        has_reference=frame.has_reference, liquid_fraction=frame.liquid_fraction, slot_force=frame.slot_force,
        grid_force=frame.grid_force, valid=frame.material_valid)
    step.set(stress=result.stress, pressure=result.pressure, reference_gradient=result.reference_gradient,
             has_reference=result.has_reference, liquid_fraction=result.liquid_fraction)
    return frame.piola, frame.tau, result.slot_force, result.grid_force, result.valid
