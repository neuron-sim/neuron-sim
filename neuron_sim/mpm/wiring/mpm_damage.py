"""Irreversible tensile damage as the MPM stress model:
``Options(stress=ops.Use('mpm_damage', onset=..., failure=...))``.

It takes the place of ``mpm_stress_scatter``: StVK with the frame's ``deformation_gradient`` at the
start of the step, ``reference_volume``, ``lame_lambda`` and ``shear_modulus``, whose tensile part is
softened by the damage d(H). H is the added field ``damage_energy`` (peak tensile energy density,
Pa), advanced by the operator. Constants: ``onset`` and ``failure`` (Pa; d ramps from 0 to 1 between
them), scalars or (nenv, nparticle). Written: ``piola``, ``tau``, ``slot_force``, ``grid_force``,
``material_valid`` (the operator's valid particles) and ``damage_energy``. The damage itself
(clip((H - onset) / (failure - onset), 0, 1)), the tensile drive and the dissipation are not kept.
"""

from neuron_sim import ops

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('onset', 'failure')
OPTIONAL = {}
READS = ()


def run(step, onset, failure):
    """Return ``(piola, tau, slot_force, grid_force, material_valid)`` of the stress stage."""
    frame = step.frame
    result = ops.run(
        'mpm_damage', frame.deformation_gradient, frame.damage_energy, frame.reference_volume, frame.lame_lambda,
        frame.shear_modulus, onset, failure, frame.node_index, frame.weight_gradient, step.active, frame.neighbor_valid,
        step.nnode, device=step.device)
    step.set(damage_energy=result.history)
    return result.piola, result.tau, result.slot_force, result.grid_force, result.valid
