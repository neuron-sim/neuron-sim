"""Surface convection of the particles after the MPM advance:
``Options(terms=(ops.Use('mpm_convective_heat', ...),))``.

The term runs after every step on the stencil of the step just taken (``node_index``, ``weight``,
``neighbor_valid``). Each exposed particle relaxes toward the flow temperature sampled from the grid
for one step of the model timestep, and the heat is shared over the grid; it advances the added field
``enthalpy`` (total particle enthalpy, J) and writes the recovered particle ``temperature`` (K) and
``liquid_fraction``. Constants: ``specific_heat`` (scalar or (nenv, nparticle)), ``area`` (exposed
area per particle), ``ambient`` (flow temperature) and ``convection`` (h) broadcast over (nenv, node),
and the phase tables ``solidus``, ``liquidus`` and ``latent_heat`` (0 for none), broadcast over
particles. The sampled fields, grid fields and heats are not kept. The operator runs on the Sim's
device: on ``"cpu"`` its NumPy reference, on ``"simulator"`` and ``"trainium"`` its kernel.
"""

from neuron_sim import ops
from neuron_sim.mpm.wiring import _thermal

__all__ = ['run']


def run(sim, device, particle_mass, enthalpy, particle_valid, node_index, weight, neighbor_valid, specific_heat, area,
        ambient, convection, solidus, liquidus, latent_heat):
    """Return ``{'enthalpy', 'temperature', 'liquid_fraction'}`` after the convection step, whole batch."""
    dt, shape = _thermal.grid(sim, particle_mass.dtype)
    result = ops.run(
        'mpm_convective_heat', particle_mass, _thermal.per_particle(specific_heat, particle_mass), enthalpy,
        particle_valid, node_index, weight, neighbor_valid, shape, dt, area=area, ambient=ambient,
        convection=convection, solidus=solidus, liquidus=liquidus, latent_heat=latent_heat, device=device)
    return {'enthalpy': result.particle_enthalpy, 'temperature': result.particle_temperature,
            'liquid_fraction': result.liquid_fraction}
