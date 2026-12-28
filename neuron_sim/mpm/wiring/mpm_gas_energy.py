"""Ideal gas as the MPM stress model: ``Options(stress=ops.Use('mpm_gas_energy', specific_heat=..., gamma=...))``.

It takes the place of ``mpm_stress_scatter``. The pressure force +V p grad N is scattered at the
state at the start of the step: volume V0 J (``reference_volume`` times ``volume_ratio``) and the
added field ``specific_energy`` (J/kg). After the gradient stage the same operator compresses the
gas adiabatically from V0 J to V0 J' (the J kept at the end of the step) and adds the heat
``external_heat`` (J per particle per step): ``specific_energy`` and ``pressure`` (the final
pressure) are written. The force comes from the first call (volume unchanged, no heat), the energy
from the second; the operator's force depends on the start state only. Constants:
``specific_heat`` (cv, J/(kg K)) and ``gamma``, scalars or (nenv, nparticle); optional
``external_heat`` (default 0). Written: ``grid_force``, ``material_valid`` (the operator's valid
particles), ``specific_energy``, ``pressure``; ``piola``, ``tau`` and ``slot_force`` stay zero.
Temperature (u / cv), density and work are not kept.
"""

from functools import partial

from neuron_sim import ops

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('specific_heat', 'gamma')
OPTIONAL = {'external_heat': 0}
READS = ()


def run(step, specific_heat, gamma, external_heat=0):
    """Return ``(piola, tau, slot_force, grid_force, material_valid)`` of the stress stage."""
    frame = step.frame
    gas = partial(ops.run, 'mpm_gas_energy', device=step.device)
    before = frame.reference_volume * frame.volume_ratio
    energy = frame.specific_energy
    result = gas(frame.particle_mass, before, before, energy, specific_heat, gamma, 0, frame.node_index,
                 frame.weight_gradient, step.active, frame.neighbor_valid, step.nnode)

    def compress(step, volume_ratio):
        after = step.frame.reference_volume * volume_ratio
        final = gas(step.frame.particle_mass, before, after, energy, specific_heat, gamma, external_heat,
                    step.frame.node_index, step.frame.weight_gradient, step.active, step.frame.neighbor_valid,
                    step.nnode)
        step.set(specific_energy=final.specific_energy, pressure=final.pressure)

    step.finish.append(compress)
    return frame.piola, frame.tau, frame.slot_force, result.grid_force, result.valid
