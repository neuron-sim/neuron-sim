"""Directional thermal expansion before temperature-shifted Maxwell branches, as the MPM stress model:
``Options(stress=ops.Use('mpm_thermo_visco', branch_modulus=..., relaxation_time=..., temperature_knots=...,
shift_factors=..., reference_temperature=..., expansion_coefficient=...))``.

It takes the place of ``mpm_stress_scatter``: F = Fe Ft, Ft stretching along the added field
``reference_axes`` by 1 + alpha (T - T0) per axis, and the ``mpm_thermo_relaxation`` response on Fe,
with the frame's ``deformation_gradient`` at the start of the step, ``reference_volume``,
``lame_lambda`` and ``shear_modulus`` and the added field ``temperature`` (held over the step). The
branch histories are the added field ``branch_strain`` (particle, branch, 3, 3) and the shifted clock
the added field ``reduced_time``, both advanced by the operator; ``sim.solver('mpm').reset`` restores
them for the reset environments. Constants: the material tables of ``mpm_thermo_relaxation``
(``branch_modulus``, ``relaxation_time``, ``temperature_knots``, ``shift_factors``; material from the
added field ``material_id``, one table row per particle, ``neuron_sim.mpm.wiring._materials``), and
``reference_temperature`` (K) and ``expansion_coefficient`` (per axis, (3,)), shared or per particle.
Written: ``tau`` (the Kirchhoff stress of Fe), ``slot_force``, ``grid_force``, ``material_valid`` (the
operator's valid particles), ``branch_strain`` and ``reduced_time``; ``piola`` stays zero. The thermal
and elastic parts of F, the shift factor, the reduced step, the strain, the second Piola stress, the
dissipation and the stretch and frame flags are not kept.
"""

from neuron_sim import ops
from neuron_sim.mpm.wiring import _materials

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('branch_modulus', 'relaxation_time', 'temperature_knots', 'shift_factors', 'reference_temperature',
             'expansion_coefficient')
OPTIONAL = {}
READS = ()


def run(step, branch_modulus, relaxation_time, temperature_knots, shift_factors, reference_temperature,
        expansion_coefficient):
    """Return ``(piola, tau, slot_force, grid_force, material_valid)`` of the stress stage."""
    frame = step.frame
    index, valid, (lame, shear), (branch, time, knots, factors) = _materials.rows(
        frame.material_id, step.active, (frame.lame_lambda, frame.shear_modulus),
        ((branch_modulus, 2), (relaxation_time, 2), (temperature_knots, 2), (shift_factors, 2)))
    result = ops.run(
        'mpm_thermo_visco', frame.deformation_gradient, frame.branch_strain, frame.reference_volume, index, lame, shear,
        branch, time, frame.temperature, knots, factors, step.dt, frame.node_index, frame.weight_gradient, valid,
        frame.neighbor_valid, reference_temperature, expansion_coefficient, frame.reference_axes,
        reduced_time=frame.reduced_time, nnode=step.nnode, device=step.device)
    step.set(branch_strain=result.internal_strain, reduced_time=result.reduced_time)
    return frame.piola, result.kirchhoff, result.slot_force, result.grid_force, result.valid
