"""Directional thermal expansion as the MPM stress model: ``Options(stress=ops.Use('mpm_aniso_expansion', ...))``.

It takes the place of ``mpm_stress_scatter``: F = Fe Ft with Ft = A.T diag(1 + alpha (T - T0)) A and
StVK on Fe, with the frame's ``deformation_gradient`` at the start of the step, ``reference_volume``,
``lame_lambda`` and ``shear_modulus``, the added fields ``temperature`` and ``reference_axes`` (rows of
A). Constants: ``reference_temperature`` (T0, scalar or (nenv, nparticle)) and
``expansion_coefficient`` (alpha per axis, (3,) or (nenv, nparticle, 3)). Written: ``piola``, ``tau``,
``slot_force``, ``grid_force`` and ``material_valid`` as the elastic stage writes them; the thermal
and elastic parts of F and the stretch and frame flags are not kept. Temperature is not changed.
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
        'mpm_aniso_expansion', frame.deformation_gradient, frame.temperature, reference_temperature,
        expansion_coefficient, frame.reference_axes, frame.reference_volume, frame.lame_lambda, frame.shear_modulus,
        frame.node_index, frame.weight_gradient, step.active, frame.neighbor_valid, step.nnode, device=step.device)
    return result.piola, result.tau, result.slot_force, result.grid_force, result.valid
