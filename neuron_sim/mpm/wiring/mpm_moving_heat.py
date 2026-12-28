"""Moving volumetric heat sources after the MPM advance: ``Options(terms=(ops.Use('mpm_moving_heat', ...),))``.

The term runs after every step on the particles where the step left them (``particle_position``,
``volume`` = V0 J); the material of a particle is the added field ``material_id``. Each source
moves on the straight path ``start + velocity * t`` and deposits its power over the step just taken
(from ``time - dt`` to ``time``) into the particles within its radius. It advances the added field
``enthalpy`` (total particle enthalpy, J) and writes the recovered particle ``temperature`` (K) and
``liquid_fraction``. Constants: the thermal tables ``specific_heat``, ``solidus``, ``liquidus`` and
``latent_heat`` (per material and per mass, (material,)), ``start`` and ``velocity`` ((source, 3)
shared by every environment or (nenv, source, 3)), ``radius`` and ``power`` (W; (source,) or (nenv,
source)) and ``material_mask`` (materials each source heats, (source, material) or (nenv, source,
material)). Every source is on; the source ledgers are not kept. The operator runs on the Sim's device: its
NumPy reference on ``'cpu'``; on ``'simulator'`` and ``'trainium'`` its kernel, built for the frame's capacity, the
sources and the materials, launched port by port.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _ports, _thermal
from neuron_sim.mpm.wiring.advance import environment_table

__all__ = ['run']


def run(sim, time, particle_position, particle_mass, volume, material_id, particle_valid, enthalpy, specific_heat,
        solidus, liquidus, latent_heat, start, velocity, radius, power, material_mask):
    """Return ``{'enthalpy', 'temperature', 'liquid_fraction'}`` after the deposit, whole batch."""
    nenv, dtype = len(particle_mass), particle_mass.dtype
    dt, _ = _thermal.grid(sim, dtype)
    begin, end = _thermal.path(start, velocity, time, dt, nenv, dtype)
    tables = (np.asarray(value, dtype) for value in (specific_heat, solidus, liquidus, latent_heat))
    inputs = (particle_position, particle_mass, volume, material_id, particle_valid, enthalpy, *tables, begin, end,
              environment_table(radius, nenv, dtype, 2), environment_table(power, nenv, dtype, 2),
              environment_table(material_mask, nenv, np.bool_, 3), dt)
    if sim._device == 'reference':
        result = ops.reference('mpm_moving_heat')(*inputs)
    else:
        mask = inputs[-2]
        sizes = dict(nparticle=particle_mass.shape[1], nsource=mask.shape[1], nmaterial=mask.shape[2])
        result = _ports.call('mpm_moving_heat', sim._device, nenv, sizes, *inputs, np.ones(mask.shape[:2], bool),
                             **dict.fromkeys(('particle_enthalpy', 'particle_temperature', 'liquid_fraction'),
                                             particle_mass))
    return {'enthalpy': result.particle_enthalpy, 'temperature': result.particle_temperature,
            'liquid_fraction': result.liquid_fraction}
