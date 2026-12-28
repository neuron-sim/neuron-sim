"""Isotropic thermal expansion as the MPM stress model: ``Options(stress=ops.Use('mpm_thermoelastic', ...))``.

It takes the place of ``mpm_stress_scatter``: F = Fe Ft with Ft = (1 + alpha (T - T0)) I and StVK on
Fe, with the frame's ``deformation_gradient`` at the start of the step, ``reference_volume``,
``lame_lambda`` and ``shear_modulus``, and the added field ``temperature``. Constants:
``reference_temperature`` (T0) and ``expansion_coefficient`` (alpha), scalars or (nenv, nparticle).
Written: ``piola``, ``tau``, ``slot_force``, ``grid_force`` and ``material_valid`` as the elastic stage
writes them; the thermal and elastic parts of F are not kept. Temperature is not changed.
"""

from neuron_sim import ops

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('reference_temperature', 'expansion_coefficient')
OPTIONAL = {}
READS = ()


def run(step, reference_temperature, expansion_coefficient):
    """Return ``(piola, tau, slot_force, grid_force, material_valid)`` of the stress stage."""
    frame = step.frame
    result = ops.run(
        'mpm_thermoelastic', frame.deformation_gradient, frame.temperature, reference_temperature,
        expansion_coefficient, frame.reference_volume, frame.lame_lambda, frame.shear_modulus, frame.node_index,
        frame.weight_gradient, step.active, frame.neighbor_valid, step.nnode, device=step.device)
    return result.piola, result.tau, result.slot_force, result.grid_force, result.valid
