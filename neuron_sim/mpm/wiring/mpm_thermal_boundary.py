"""Conduction and heat exchange on the outer grid faces after the MPM advance:
``Options(terms=(ops.Use('mpm_thermal_boundary', ...),))``.

The term runs after every step on the stencil of the step just taken (``node_index``, ``weight``,
``neighbor_valid``) and advances the added field ``specific_energy`` (internal energy per mass, J/kg,
u = c T) by one explicit step of the model timestep: conduction through the grid faces plus heat flux,
convection and fixed temperature on the six outer faces of the grid. The operator works on the total
energy U = m u; particles without mass keep their ``specific_energy``. Constants: ``specific_heat``
(scalar or (nenv, nparticle)), ``conductance`` (scalar or xyz per face) and the face data ``area``,
``flux``, ``convection``, ``ambient``, ``fixed`` (boolean) and ``fixed_temperature``, broadcast over
(nenv, node, 6) with faces ordered -x, +x, -y, +y, -z, +z. Every face is enabled. The grid fields and
heat ledgers are not kept. The operator runs on the Sim's device: on ``"cpu"`` its NumPy reference, on
``"simulator"`` and ``"trainium"`` its kernel.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _thermal

__all__ = ['run']


def run(sim, device, particle_mass, specific_energy, particle_valid, node_index, weight, neighbor_valid, specific_heat,
        conductance, area, flux, convection, ambient, fixed, fixed_temperature):
    """Return ``{'specific_energy'}`` after the step, whole batch."""
    dt, shape = _thermal.grid(sim, particle_mass.dtype)
    result = ops.run(
        'mpm_thermal_boundary', particle_mass, _thermal.per_particle(specific_heat, particle_mass),
        particle_mass * specific_energy, particle_valid, node_index, weight, neighbor_valid, shape, conductance, dt,
        area=area, flux=flux, convection=convection, ambient=ambient, fixed=fixed, fixed_temperature=fixed_temperature,
        device=device)
    energy = np.divide(result.particle_energy, particle_mass, out=specific_energy.copy(), where=particle_mass > 0)
    return {'specific_energy': energy}
