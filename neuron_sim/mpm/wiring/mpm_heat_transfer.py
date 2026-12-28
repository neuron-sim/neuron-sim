"""Heat conduction after the MPM advance: ``Options(terms=(ops.Use('mpm_heat_transfer', ...),))``.

The term runs after every step on the stencil of the step just taken (``node_index``, ``weight``,
``neighbor_valid``) and advances the added field ``temperature`` by one explicit conduction step of
the model timestep through the grid faces. Constants: ``specific_heat`` (scalar or (nenv, nparticle)),
``conductance`` (scalar or xyz per face), ``boundary_power`` (W into each occupied node, positive
inward, broadcast over (nenv, node); 0 for none), ``fixed`` (boolean, broadcast over (nenv, node);
False for none) and ``fixed_temperature`` (K of the fixed nodes, broadcast over (nenv, node)). The
operator's ``boundary_heat`` and grid fields are not kept. The operator runs on the Sim's device: on
``"cpu"`` its NumPy reference, on ``"simulator"`` and ``"trainium"`` its kernel.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _thermal

__all__ = ['run']


def run(sim, device, particle_mass, temperature, particle_valid, node_index, weight, neighbor_valid, specific_heat,
        conductance, boundary_power, fixed, fixed_temperature):
    """Return ``{'temperature'}`` after the conduction step, whole batch."""
    dt, shape = _thermal.grid(sim, particle_mass.dtype)
    nodes = (len(particle_mass), int(np.prod(shape)))
    fixed = np.ascontiguousarray(np.broadcast_to(np.asarray(fixed, np.bool_), nodes))
    result = ops.run(
        'mpm_heat_transfer', particle_mass, _thermal.per_particle(specific_heat, particle_mass), temperature,
        particle_valid, node_index, weight, neighbor_valid, shape, conductance, dt, boundary_power=boundary_power,
        fixed=fixed, fixed_temperature=fixed_temperature, device=device)
    return {'temperature': result.particle_temperature}
