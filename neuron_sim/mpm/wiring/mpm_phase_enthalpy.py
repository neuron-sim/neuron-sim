"""Heat conduction with melting and freezing after the MPM advance:
``Options(terms=(ops.Use('mpm_phase_enthalpy', ...),))``.

The term runs after every step on the stencil of the step just taken (``node_index``, ``weight``,
``neighbor_valid``) and advances the added field ``enthalpy`` (total particle enthalpy
H = m (c T + L f), J) by one explicit conduction step of the model timestep through the grid faces.
It writes the recovered particle ``temperature`` (K) and ``liquid_fraction`` to their added fields.
Constants: ``specific_heat``, ``solidus``, ``liquidus`` and ``latent_heat`` (per mass; scalars or
(nenv, nparticle)), ``conductance`` (scalar or xyz per face) and ``boundary_power`` (W into each
occupied node, broadcast over (nenv, node); 0 for none). The grid fields and heats are not kept. The
operator runs on the Sim's device: its NumPy reference on ``'cpu'``; on ``'simulator'`` and ``'trainium'`` its
kernel, built for the frame's capacities and grid shape, launched port by port.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _ports, _thermal

__all__ = ['run']


def run(sim, particle_mass, enthalpy, particle_valid, node_index, weight, neighbor_valid, specific_heat, solidus,
        liquidus, latent_heat, conductance, boundary_power):
    """Return ``{'enthalpy', 'temperature', 'liquid_fraction'}`` after the conduction step, whole batch."""
    dt, shape = _thermal.grid(sim, particle_mass.dtype)
    tables = (_thermal.per_particle(value, particle_mass) for value in (specific_heat, solidus, liquidus, latent_heat))
    inputs = (particle_mass, *tables, enthalpy, particle_valid, node_index, weight, neighbor_valid)
    if sim._device == 'reference':
        result = ops.reference('mpm_phase_enthalpy')(*inputs, shape, conductance, dt, boundary_power=boundary_power)
    else:
        nenv, nparticle, nneighbor = node_index.shape
        sizes = dict(nparticle=nparticle, nneighbor=nneighbor, grid_shape=tuple(int(size) for size in shape))
        result = _ports.call('mpm_phase_enthalpy', sim._device, nenv, sizes, *inputs,
                             np.asarray(conductance, particle_mass.dtype), dt,
                             np.asarray(boundary_power, particle_mass.dtype),
                             **dict.fromkeys(('particle_enthalpy', 'particle_temperature', 'liquid_fraction'),
                                             particle_mass))
    return {'enthalpy': result.particle_enthalpy, 'temperature': result.particle_temperature,
            'liquid_fraction': result.liquid_fraction}
