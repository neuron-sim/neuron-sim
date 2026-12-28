"""Small-strain J2 plasticity as the MPM stress model:
``Options(stress=ops.Use('mpm_deviatoric_plasticity', yield_stress=..., hardening_modulus=...))``.

It takes the place of ``mpm_stress_scatter``. The total small strain is the symmetric part of the
displacement gradient of the frame's ``deformation_gradient`` at the start of the step,
(F + F.T) / 2 - I; the volume is V0 J (``reference_volume`` times ``volume_ratio``); the shear
modulus is the frame's ``shear_modulus``. The added fields ``plastic_strain`` and
``equivalent_plastic_strain`` carry the plastic history. The model is deviatoric: no pressure.
Constants: ``yield_stress`` and ``hardening_modulus`` (Pa), scalars or (nenv, nparticle). Written:
``grid_force``, ``slot_force``, ``stress`` (deviatoric Cauchy), ``material_valid`` (the operator's
valid particles) and both history fields; ``piola`` and ``tau`` stay zero. The trial stress and the
plastic increment are not kept.
"""

import numpy as np

from neuron_sim.mpm.wiring import _ports

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('yield_stress', 'hardening_modulus')
OPTIONAL = {}
READS = ()


def run(step, yield_stress, hardening_modulus):
    """Return ``(piola, tau, slot_force, grid_force, material_valid)`` of the stress stage."""
    frame = step.frame
    gradient = frame.deformation_gradient
    strain = (gradient + gradient.swapaxes(-1, -2)) / 2 - np.eye(3, dtype=gradient.dtype)
    result = _ports.stage(
        step, 'mpm_deviatoric_plasticity', (
            strain, frame.plastic_strain, frame.equivalent_plastic_strain, frame.reference_volume * frame.volume_ratio,
            frame.shear_modulus, yield_stress, hardening_modulus, frame.node_index, frame.weight_gradient, step.active,
            frame.neighbor_valid), (step.nnode,),
        stress=frame.stress, plastic_strain=frame.plastic_strain,
        equivalent_plastic_strain=frame.equivalent_plastic_strain, slot_force=frame.slot_force,
        grid_force=frame.grid_force, valid=frame.material_valid)
    step.set(stress=result.stress, plastic_strain=result.plastic_strain,
             equivalent_plastic_strain=result.equivalent_plastic_strain)
    return frame.piola, frame.tau, result.slot_force, result.grid_force, result.valid
