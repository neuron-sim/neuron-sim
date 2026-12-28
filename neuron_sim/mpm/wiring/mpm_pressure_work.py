"""Pressure work with thermal pressure as a grid force term.

``Options(force_terms=(ops.Use('mpm_pressure_work', specific_heat=..., thermal_pressure_coefficient=...),))``

It runs after the stress stage, before the grid solve. The volume change it charges is the one of the
previous step: from V0 J at the start of the previous step (the added field
``previous_volume_ratio``, initially the frame's ``volume_ratio``) to V0 J now (``volume_ratio`` at
the start of this step). The added field ``specific_energy`` (J/kg) is advanced by the work
-p_old (V_new - V_old), with p = p_ref + K (1 - V / V0) + beta (T - T_ref), T = e / cv and K the
frame's ``bulk_modulus``; its force +V_new p_new grad N is added to ``grid_force`` and its pressure to
``pressure``, on top of the stress model. ``previous_volume_ratio`` then becomes this step's J.
Constants: ``specific_heat`` (cv) and ``thermal_pressure_coefficient`` (beta), scalars or
(nenv, nparticle); optional ``reference_pressure`` and ``reference_temperature`` (default 0).
Temperature, energy totals and the residual are not kept.
"""

from neuron_sim import ops

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('specific_heat', 'thermal_pressure_coefficient')
OPTIONAL = {'reference_pressure': 0, 'reference_temperature': 0}
READS = ()


def run(step, specific_heat, thermal_pressure_coefficient, reference_pressure=0, reference_temperature=0):
    frame = step.frame
    result = ops.run(
        'mpm_pressure_work', frame.particle_mass, frame.reference_volume * frame.previous_volume_ratio,
        frame.reference_volume * frame.volume_ratio, frame.specific_energy, specific_heat, frame.reference_volume,
        frame.bulk_modulus, thermal_pressure_coefficient, frame.node_index, frame.weight_gradient, step.active,
        frame.neighbor_valid, step.nnode, reference_pressure=reference_pressure,
        reference_temperature=reference_temperature, device=step.device)
    step.force = step.force + result.grid_force
    step.set(specific_energy=result.specific_energy, previous_volume_ratio=frame.volume_ratio.copy())
    step.add(pressure=result.pressure)
