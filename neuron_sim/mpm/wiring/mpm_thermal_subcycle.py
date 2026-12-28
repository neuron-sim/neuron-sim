"""Thermal substeps with phase change and boundary exchange after the MPM advance:
``Options(terms=(ops.Use('mpm_thermal_subcycle', ...),))``.

The term runs after every step on the stencil of the step just taken (``node_index``, ``weight``,
``neighbor_valid``), frozen for ``substeps`` equal thermal substeps that together last the model
timestep. Each substep injects the particle ``power``, conducts through the grid faces and exchanges
heat on the six outer grid faces (flux, convection, fixed temperature, as ``mpm_thermal_boundary``).
It advances the added field ``enthalpy`` (total particle enthalpy, J), writes the recovered particle
``temperature`` (K) and ``liquid_fraction``, and accumulates the heat each particle received in the
added field ``subcycle_history`` (J). Constants: ``specific_heat``, ``solidus``, ``liquidus`` and
``latent_heat`` (per mass; scalars or (nenv, nparticle)), ``conductance`` (scalar or xyz per face),
``substeps``, ``power`` (W per particle, broadcast over (nenv, nparticle)), and the face data
``area``, ``flux``, ``convection``, ``ambient``, ``fixed`` (boolean) and ``fixed_temperature``,
broadcast over (nenv, node, 6) with faces ordered -x, +x, -y, +y, -z, +z. Every face is enabled; no
frame heat. The per-substep records and heat totals are not kept. The operator runs on the Sim's
device: on ``"cpu"`` its NumPy reference, on ``"simulator"`` and ``"trainium"`` its kernel.
"""

from neuron_sim import ops
from neuron_sim.mpm.wiring import _thermal

__all__ = ['run']


def run(sim, device, particle_mass, enthalpy, particle_valid, node_index, weight, neighbor_valid, subcycle_history,
        specific_heat, solidus, liquidus, latent_heat, conductance, substeps, power, area, flux, convection, ambient,
        fixed, fixed_temperature):
    """Return ``{'enthalpy', 'temperature', 'liquid_fraction', 'subcycle_history'}`` after the substeps."""
    dt, shape = _thermal.grid(sim, particle_mass.dtype)
    tables = (_thermal.per_particle(value, particle_mass) for value in (specific_heat, solidus, liquidus, latent_heat))
    result = ops.run(
        'mpm_thermal_subcycle', particle_mass, *tables, enthalpy, particle_valid, node_index, weight, neighbor_valid,
        shape, conductance, _thermal.schedule(dt, substeps), power=power, area=area, flux=flux, convection=convection,
        ambient=ambient, fixed=fixed, fixed_temperature=fixed_temperature, history=subcycle_history, device=device)
    return {'enthalpy': result.particle_enthalpy, 'temperature': result.particle_temperature,
            'liquid_fraction': result.liquid_fraction, 'subcycle_history': result.history}
