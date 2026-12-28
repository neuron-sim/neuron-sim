"""Species diffusion after the MPM advance:
``Options(terms=(ops.Use('mpm_species_transport', diffusivity=..., exchange=...),))``.

The term runs after every step on the stencil of the step just taken (``node_index``, ``weight``,
``neighbor_valid``) and advances the added field ``species_fraction`` (mass fraction in [0, 1]) by one
explicit conservative diffusion step of the model timestep over the grid, within each of the two
materials of the added field ``material_id`` (0 and 1; another material on the grid is refused by the
operator). Constants: ``diffusivity`` (mass per unit fraction difference and time, scalar or per
environment) and ``exchange`` (bool: also between the two materials at a node and across faces). The
operator's grid fields are not kept. The operator runs on the Sim's device: on ``"cpu"`` its NumPy
reference, on ``"simulator"`` and ``"trainium"`` its kernel.
"""

from neuron_sim import ops
from neuron_sim.mpm.wiring import _thermal

__all__ = ['run']


def run(sim, device, particle_mass, species_fraction, material_id, particle_valid, node_index, weight, neighbor_valid,
        diffusivity, exchange):
    """Return ``{'species_fraction'}`` after the diffusion step, whole batch."""
    dt, shape = _thermal.grid(sim, particle_mass.dtype)
    result = ops.run(
        'mpm_species_transport', particle_mass, species_fraction, material_id, particle_valid, node_index, weight,
        neighbor_valid, shape, diffusivity, dt, exchange=bool(exchange), device=device)
    return {'species_fraction': result.particle_fraction}
