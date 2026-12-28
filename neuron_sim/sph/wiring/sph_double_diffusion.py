"""Heat and solute diffusion with joint buoyancy after every step: the ``after`` row of ``sph_double_diffusion``.

Constants: ``channel`` (the species channel of ``concentration``), ``diffusivity`` (scalar),
``heat_capacity`` (total J/K of a particle), ``conductivity``, ``reference_temperature``,
``reference_concentration``, ``thermal_expansion``, ``solutal_contraction`` (scalar or ``(E, N)``)
and ``gravity`` (``(3,)`` or ``(E, 3)``). The operator builds its own cell pairs, ``capacity`` of
the SPH ``Config``. The reference density is the rest density ``material_params[..., 0]``; the
background acceleration is zero, because the step has already applied every other force. The row
writes ``temperature``, ``concentration``, ``vel`` and the ledgers ``cumulative_heat`` and
``cumulative_exchange``; the operator's positions are not written, the step moves the particles.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.wiring._groups import by_particle, by_support

__all__ = ['entry']


def entry(sim, vel, temperature, concentration, cumulative_heat, cumulative_exchange, dt, channel, heat_capacity,
          conductivity, diffusivity, reference_temperature, reference_concentration, thermal_expansion,
          solutal_contraction, gravity):
    """Advance one frame of double diffusion for one step ``dt`` (E,) on the state the step left.

    Each group of environments with one support radius is one call, with that radius as the
    smoothing length.
    """
    solver = sim.solver('sph')
    capacity = solver.options.config.capacity
    fields = solver.read('pos', 'mass', 'valid', 'support', 'material_params')
    pos = fields['pos']
    shape, dtype = pos.shape[:2], pos.dtype
    materials = tuple(by_particle(value, shape, dtype) for value in (
        heat_capacity, conductivity, reference_temperature, reference_concentration, thermal_expansion,
        solutal_contraction))
    heat_capacity, conductivity, reference_temperature, reference_concentration, thermal_expansion, contraction = (
        materials)
    gravity = np.broadcast_to(np.asarray(gravity, dtype), (len(pos), 3))
    rest = fields['material_params'][..., 0]
    diffusion = partial(ops.run, 'sph_double_diffusion', device=sim._device)

    def call(rows, radius):
        result = diffusion(pos[rows], vel[rows], fields['mass'][rows], fields['valid'][rows], temperature[rows],
                           concentration[rows][..., channel], heat_capacity[rows], conductivity[rows], diffusivity,
                           rest[rows], reference_temperature[rows], reference_concentration[rows],
                           thermal_expansion[rows], contraction[rows], gravity[rows], np.zeros_like(vel[rows]),
                           radius, capacity, dt[rows], cumulative_heat=cumulative_heat[rows],
                           cumulative_exchange=cumulative_exchange[rows][..., channel])
        updated, exchange = concentration[rows], cumulative_exchange[rows]
        updated[..., channel] = result['concentration']
        exchange[..., channel] = result['cumulative_exchange']
        return {'temperature': result['temperature'], 'concentration': updated, 'vel': result['vel'],
                'cumulative_heat': result['cumulative_heat'], 'cumulative_exchange': exchange}

    return by_support(fields['support'], call)
