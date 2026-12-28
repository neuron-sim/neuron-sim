"""Species exchange between two materials after the MPM advance:
``Options(terms=(ops.Use('mpm_species_partition', partition_ratio=..., transfer_coefficient=...),))``.

The term runs after every step on the stencil of the step just taken (``node_index``, ``weight``,
``neighbor_valid``) and advances the added field ``species_fraction`` (mass fraction in [0, 1]) by one
explicit finite-rate exchange step of the model timestep between material 0 and material 1 of the
added field ``material_id`` where both occupy a node or face-adjacent nodes (another material on the
grid is refused by the operator). Constants: ``partition_ratio`` (K > 0, equilibrium c1 = K c0) and
``transfer_coefficient`` (k >= 0), each scalar or per environment. The interface flags, edge fluxes
and grid fields are not kept. With ``mpm_species_transport`` in the same ``terms`` the two run in the
order given. The operator runs on the Sim's device: on ``"cpu"`` its NumPy reference, on
``"simulator"`` and ``"trainium"`` its kernel.
"""

from neuron_sim import ops
from neuron_sim.mpm.wiring import _thermal

__all__ = ['run']


def run(sim, device, particle_mass, species_fraction, material_id, particle_valid, node_index, weight, neighbor_valid,
        partition_ratio, transfer_coefficient):
    """Return ``{'species_fraction'}`` after the exchange step, whole batch."""
    dt, shape = _thermal.grid(sim, particle_mass.dtype)
    result = ops.run(
        'mpm_species_partition', particle_mass, species_fraction, material_id, particle_valid, node_index, weight,
        neighbor_valid, shape, partition_ratio, transfer_coefficient, dt, device=device)
    return {'species_fraction': result.particle_fraction}
