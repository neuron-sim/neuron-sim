"""Temperature-shifted Maxwell branches as the MPM stress model:
``Options(stress=ops.Use('mpm_thermo_relaxation', branch_modulus=..., relaxation_time=...,
temperature_knots=..., shift_factors=...))``.

It takes the place of ``mpm_stress_scatter``: a StVK spring with the frame's ``lame_lambda`` and
``shear_modulus`` in parallel with Maxwell branches whose clock runs at dt / a(T), on the frame's
``deformation_gradient`` at the start of the step, ``reference_volume`` and the added field
``temperature`` (held over the step). The branch histories are the added field ``branch_strain``
(particle, branch, 3, 3) and the shifted clock the added field ``reduced_time``, both advanced by the
operator. Constants: material tables ``branch_modulus`` (Pa) and ``relaxation_time`` (s),
(material, branch), and the shift curve ``temperature_knots`` (K, increasing) and ``shift_factors``
(positive), (material, knot); a table with fewer axes is shared by every material. The material of a
particle is the added field ``material_id``; each particle gets its own table row
(``neuron_sim.mpm.wiring._materials``). Written: ``tau`` (the Kirchhoff stress), ``slot_force``,
``grid_force``, ``material_valid`` (the operator's valid particles), ``branch_strain`` and
``reduced_time``; ``piola`` stays zero. The shift factor, the reduced step, the Green strain, the
second Piola stress and the dissipation are not kept.
"""

from neuron_sim import ops
from neuron_sim.mpm.wiring import _materials

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('branch_modulus', 'relaxation_time', 'temperature_knots', 'shift_factors')
OPTIONAL = {}
READS = ()


def run(step, branch_modulus, relaxation_time, temperature_knots, shift_factors):
    """Return ``(piola, tau, slot_force, grid_force, material_valid)`` of the stress stage."""
    frame = step.frame
    index, valid, (lame, shear), (branch, time, knots, factors) = _materials.rows(
        frame.material_id, step.active, (frame.lame_lambda, frame.shear_modulus),
        ((branch_modulus, 2), (relaxation_time, 2), (temperature_knots, 2), (shift_factors, 2)))
    result = ops.run(
        'mpm_thermo_relaxation', frame.deformation_gradient, frame.branch_strain, frame.reference_volume, index, lame,
        shear, branch, time, frame.temperature, knots, factors, step.dt, frame.node_index, frame.weight_gradient, valid,
        frame.neighbor_valid, step.nnode, reduced_time=frame.reduced_time, device=step.device)
    step.set(branch_strain=result.internal_strain, reduced_time=result.reduced_time)
    return frame.piola, result.kirchhoff, result.slot_force, result.grid_force, result.valid
