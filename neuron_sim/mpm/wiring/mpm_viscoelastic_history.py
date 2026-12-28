"""Standard linear solid as the MPM stress model:
``Options(stress=ops.Use('mpm_viscoelastic_history', branch_modulus=..., relaxation_time=...))``.

It takes the place of ``mpm_stress_scatter``: a StVK spring with the frame's ``lame_lambda`` and
``shear_modulus`` in parallel with one Maxwell branch, on the frame's ``deformation_gradient`` at the
start of the step and ``reference_volume``, over the model timestep. The branch history is the added
field ``internal_strain``, advanced by the operator. Constants: material tables ``branch_modulus``
(Pa; 0 disables the branch) and ``relaxation_time`` (s), (material,) or one value for every material,
indexed by the added field ``material_id``; each particle gets its own table row
(``neuron_sim.mpm.wiring._materials``). Written: ``tau`` (the Kirchhoff stress), ``slot_force``,
``grid_force``, ``material_valid`` (the operator's valid particles) and ``internal_strain``;
``piola`` stays zero (the operator gives the second Piola stress, which is not kept, nor is the Green
strain).
"""

from neuron_sim import ops
from neuron_sim.mpm.wiring import _materials

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('branch_modulus', 'relaxation_time')
OPTIONAL = {}
READS = ()


def run(step, branch_modulus, relaxation_time):
    """Return ``(piola, tau, slot_force, grid_force, material_valid)`` of the stress stage."""
    frame = step.frame
    index, valid, (lame, shear), (branch, time) = _materials.rows(
        frame.material_id, step.active, (frame.lame_lambda, frame.shear_modulus),
        ((branch_modulus, 1), (relaxation_time, 1)))
    result = ops.run(
        'mpm_viscoelastic_history', frame.deformation_gradient, frame.internal_strain, frame.reference_volume, index,
        lame, shear, branch, time, step.dt, frame.node_index, frame.weight_gradient, valid, frame.neighbor_valid,
        step.nnode, device=step.device)
    step.set(internal_strain=result.internal_strain)
    return frame.piola, result.kirchhoff, result.slot_force, result.grid_force, result.valid
