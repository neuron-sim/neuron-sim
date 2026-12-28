"""Concentration-driven swelling as the MPM stress model:
``Options(stress=ops.Use('mpm_solutal_strain', reference_concentration=..., expansion_coefficient=...))``.

It takes the place of ``mpm_stress_scatter``: F = Fe Fs with Fs = (1 + beta (c - c0)) I and StVK on Fe,
with the frame's ``deformation_gradient`` at the start of the step, ``reference_volume``,
``lame_lambda`` and ``shear_modulus``; c is the added field ``species_fraction`` (a mass fraction,
held over the step; ``mpm_species_transport`` and ``mpm_species_partition`` advance it). Constants:
``reference_concentration`` (c0, scalar or (nenv, nparticle)) and ``expansion_coefficient`` (beta per
material, (material,)), indexed by the added field ``material_id``. Written: ``piola``, ``tau``,
``slot_force``, ``grid_force`` and ``material_valid`` as the elastic stage writes them; the solutal
and elastic parts of F, their ratios, the Cauchy stress and the energy are not kept.
"""

import numpy as np

from neuron_sim import ops

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('reference_concentration', 'expansion_coefficient')
OPTIONAL = {}
READS = ()


def run(step, reference_concentration, expansion_coefficient):
    """Return ``(piola, tau, slot_force, grid_force, material_valid)`` of the stress stage."""
    frame = step.frame
    result = ops.run(
        'mpm_solutal_strain', frame.deformation_gradient, frame.species_fraction, reference_concentration,
        frame.material_id, np.atleast_1d(np.asarray(expansion_coefficient, frame.deformation_gradient.dtype)),
        frame.reference_volume, frame.lame_lambda, frame.shear_modulus, frame.node_index, frame.weight_gradient,
        step.active, frame.neighbor_valid, step.nnode, device=step.device)
    return result.piola, result.tau, result.slot_force, result.grid_force, result.valid
