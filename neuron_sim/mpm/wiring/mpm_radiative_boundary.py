"""Grey-body radiation to the surroundings after the MPM advance:
``Options(terms=(ops.Use('mpm_radiative_boundary', ...),))``.

The term runs after every step on the stencil of the step just taken (``node_index``, ``weight``,
``neighbor_valid``) and advances the added field ``temperature`` (K) by one implicit radiation step of
the model timestep. Constants: ``specific_heat`` (scalar or (nenv, nparticle)), ``area`` (particle
surface, broadcast over particles), ``emissivity`` and ``ambient`` (broadcast over (nenv, node)) and
``exposure`` (exposed fraction of each particle surface in [0, 1], broadcast over (nenv, nparticle); 1
for full exposure). The grid fields, heats and error flags are not kept. The operator runs on the
Sim's device: on ``"cpu"`` its NumPy reference, on ``"simulator"`` and ``"trainium"`` its kernel.
"""

from neuron_sim import ops
from neuron_sim.mpm.wiring import _thermal

__all__ = ['run']


def run(sim, device, particle_mass, temperature, particle_valid, node_index, weight, neighbor_valid, specific_heat,
        area, emissivity, ambient, exposure):
    """Return ``{'temperature'}`` after the radiation step, whole batch."""
    dt, shape = _thermal.grid(sim, particle_mass.dtype)
    result = ops.run(
        'mpm_radiative_boundary', particle_mass, _thermal.per_particle(specific_heat, particle_mass), temperature,
        particle_valid, node_index, weight, neighbor_valid, shape, dt, area=area, emissivity=emissivity,
        ambient=ambient, exposure=exposure, device=device)
    return {'temperature': result.particle_temperature}
