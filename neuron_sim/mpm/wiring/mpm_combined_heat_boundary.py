"""Heat sources and thermostats on the grid after the MPM advance:
``Options(terms=(ops.Use('mpm_combined_heat_boundary', ...),))``.

The term runs after every step on the stencil of the step just taken (``node_index``, ``weight``,
``neighbor_valid``); the material of a particle is the added field ``material_id``. It settles one
step of signed heat amounts and fixed-temperature requests per node and material, with phase change,
and advances the added field ``enthalpy`` (total particle enthalpy, J); the recovered particle
``temperature`` (K) and ``liquid_fraction`` go to their added fields. Constants, as the operator
takes them: ``specific_heat``, ``solidus``, ``liquidus`` and ``latent_heat`` (per material and per
mass; (material,) shared by every environment or (nenv, material)), ``heat`` (J per step, positive
inward; (node, material, source) or (nenv, node, material, source)), ``fixed`` and
``fixed_temperature`` ((node, material, request) or with a leading nenv axis; a request axis of
length 0 for none). In an environment with conflicting requests no heat is committed for that step.
The grid fields and heat ledgers are not kept. The operator runs on the Sim's device: on ``"cpu"``
its NumPy reference, on ``"simulator"`` and ``"trainium"`` its kernel.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring.advance import environment_table

__all__ = ['run']


def run(device, particle_mass, material_id, enthalpy, particle_valid, node_index, weight, neighbor_valid, specific_heat,
        solidus, liquidus, latent_heat, heat, fixed, fixed_temperature):
    """Return ``{'enthalpy', 'temperature', 'liquid_fraction'}`` after the step, whole batch."""
    nenv, dtype = len(particle_mass), particle_mass.dtype
    tables = (environment_table(value, nenv, dtype, 2) for value in (specific_heat, solidus, liquidus, latent_heat))
    result = ops.run(
        'mpm_combined_heat_boundary', particle_mass, material_id, enthalpy, particle_valid, node_index, weight,
        neighbor_valid, *tables, environment_table(heat, nenv, dtype, 4),
        fixed=environment_table(fixed, nenv, np.bool_, 4),
        fixed_temperature=environment_table(fixed_temperature, nenv, dtype, 4), device=device)
    return {'enthalpy': result.particle_enthalpy, 'temperature': result.particle_temperature,
            'liquid_fraction': result.liquid_fraction}
