"""Anisotropic heat conduction after the MPM advance: ``Options(terms=(ops.Use('mpm_directional_heat', ...),))``.

The term runs after every step on the stencil of the step just taken (``node_index``, ``weight``,
``weight_gradient``, ``neighbor_valid``) with the frame's ``deformation_gradient`` and
``reference_volume``; the material axes are the added field ``reference_axes``, rotated by the polar
rotation of F. The nodal temperature it conducts on is the capacity-weighted particle temperature on
the same stencil (``grid_temperature`` of ``mpm_heat_transfer`` with no conductance and no time).
It advances the added field ``temperature`` by one explicit step of the model timestep. Constants:
``specific_heat`` (scalar or (nenv, nparticle)) and ``conductivity`` (principal conductivities, (3,) or
(nenv, nparticle, 3)). No fixed nodes; ``boundary_heat`` and the grid fields are not kept. Both operators
(``mpm_heat_transfer`` for the nodal temperature, then ``mpm_directional_heat``) run on the Sim's device: on
``"cpu"`` their NumPy references, on ``"simulator"`` and ``"trainium"`` their kernels.
"""

from neuron_sim import ops
from neuron_sim.mpm.wiring import _thermal

__all__ = ['run']


def run(sim, device, particle_mass, temperature, particle_valid, node_index, weight, weight_gradient, neighbor_valid,
        deformation_gradient, reference_volume, reference_axes, specific_heat, conductivity):
    """Return ``{'temperature'}`` after the conduction step, whole batch."""
    dt, shape = _thermal.grid(sim, particle_mass.dtype)
    specific = _thermal.per_particle(specific_heat, particle_mass)
    grid_temperature = ops.run(
        'mpm_heat_transfer', particle_mass, specific, temperature, particle_valid, node_index, weight,
        neighbor_valid, shape, 0, dt.dtype.type(0), device=device).grid_temperature
    result = ops.run(
        'mpm_directional_heat', grid_temperature, particle_mass, specific, temperature, particle_valid, node_index,
        weight, weight_gradient, neighbor_valid, deformation_gradient, reference_volume, reference_axes,
        conductivity, dt, device=device)
    return {'temperature': result.particle_temperature}
