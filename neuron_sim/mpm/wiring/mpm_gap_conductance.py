"""Heat exchange across material interfaces after the MPM advance:
``Options(terms=(ops.Use('mpm_gap_conductance', ...),))``.

The term runs after every step on the stencil of the step just taken (``node_index``, ``weight``,
``neighbor_valid``); the material of a particle is the added field ``material_id``. It advances the
added field ``temperature`` by one implicit exchange of the model timestep across the given
interfaces. Constants, as the operator takes them: ``specific_heat`` (scalar or (nenv, nparticle)),
``nmaterial``, ``interface`` ((edge, 2, 2) shared by every environment or (nenv, edge, 2, 2): two
(flat node, material) endpoints per interface), ``gap``, ``area``, ``gap_conductivity``,
``contact_coefficient``, ``thickness`` and ``conductivity``. Every interface is enabled; the grid
fields and ``interface_heat`` are not kept. The operator runs on the Sim's device: on ``"cpu"`` its
NumPy reference, on ``"simulator"`` and ``"trainium"`` its kernel.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _thermal
from neuron_sim.mpm.wiring.advance import environment_table

__all__ = ['run']


def run(sim, device, particle_mass, temperature, material_id, particle_valid, node_index, weight, neighbor_valid,
        specific_heat, nmaterial, interface, gap, area, gap_conductivity, contact_coefficient, thickness, conductivity):
    """Return ``{'temperature'}`` after the exchange, whole batch."""
    dt, shape = _thermal.grid(sim, particle_mass.dtype)
    edges = environment_table(interface, len(particle_mass), np.asarray(interface).dtype, 4)
    result = ops.run(
        'mpm_gap_conductance', particle_mass, _thermal.per_particle(specific_heat, particle_mass), temperature,
        material_id, particle_valid, node_index, weight, neighbor_valid, shape, int(nmaterial), edges, gap, area,
        gap_conductivity, contact_coefficient, thickness, conductivity, dt, device=device)
    return {'temperature': result.particle_temperature}
