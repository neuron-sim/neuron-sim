"""Heat exchange with the walls after every step: the ``after`` row of ``sph_wall_heat``.

Wall temperatures are the declared state ``wall_temperature`` (E, W) and the cumulative heat of
fixed walls the ledger ``wall_external_heat`` (``Options(wall_temperature=...)``). Particles pair
with wall samples through the SPH inputs ``boundary_pair`` and ``boundary_pair_valid``.

Constants: ``heat_capacity`` (total J/K of a particle, scalar or ``(E, N)``), ``rest_density``
(kg/m³ that turns ``boundary_mass`` into sample volume, scalar or ``(E, B)``), and per wall
(scalar, ``(W,)`` or ``(E, W)``) ``wall_capacity`` (J/K), ``wall_conductivity`` (W/m/K) and
``wall_mode`` (``0`` adiabatic, ``1`` fixed, ``2`` finite). Every wall takes part. The row writes
``temperature``, ``wall_temperature`` and ``wall_external_heat``.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from neuron_sim.sph.wiring._groups import by_particle, by_support

__all__ = ['entry', 'volumes', 'walls']


def volumes(sim, fields, boundary_mass, rest_density):
    """Particle volumes ``mass / density`` of active particles (zero elsewhere) and sample volumes."""
    if not sim.solver('sph').options.config.nboundary:
        raise ValueError('wall heat needs wall samples: Config(nboundary=..., nwall=...)')
    dtype = fields['mass'].dtype
    volume = np.divide(fields['mass'], fields['density'], out=np.zeros_like(fields['mass']),
                       where=fields['active'])
    return volume, (boundary_mass / np.asarray(rest_density, dtype)).astype(dtype)


def walls(value, shape, dtype=None):
    """A per-wall constant (scalar, ``(W,)`` or ``(E, W)``) as an ``(E, W)`` array."""
    return np.broadcast_to(np.asarray(value, dtype), shape)


def entry(sim, boundary_pos, boundary_mass, boundary_valid, wall_id, boundary_pair, boundary_pair_valid,
          wall_temperature, external_heat, dt, heat_capacity, rest_density, wall_capacity, wall_conductivity,
          wall_mode):
    """Exchange heat between the particles and the walls for one step ``dt`` (E,).

    Positions, densities and temperatures are those of ``frame(sim)``, the frame the step left;
    only active particles (valid, positive finite mass) exchange. Each group of environments with
    one support radius is one call, with that radius as the kernel radius. Returns the operator's
    outputs for the whole batch.
    """
    fields = frame(sim)
    pos = fields['pos']
    dtype = pos.dtype
    volume, boundary_volume = volumes(sim, fields, boundary_mass, rest_density)
    heat_capacity = by_particle(heat_capacity, pos.shape[:2], dtype)
    shape = wall_temperature.shape
    capacity, conductivity = walls(wall_capacity, shape, dtype), walls(wall_conductivity, shape, dtype)
    mode, wall_valid = walls(wall_mode, shape), np.ones(shape, bool)
    exchange = partial(ops.run, 'sph_wall_heat', device=sim._device)

    def call(rows, radius):
        return exchange(pos[rows], fields['temperature'][rows], heat_capacity[rows], volume[rows],
                        fields['active'][rows], boundary_pos[rows], boundary_volume[rows], boundary_valid[rows],
                        wall_id[rows], wall_temperature[rows], capacity[rows], conductivity[rows], mode[rows],
                        wall_valid[rows], boundary_pair[rows], boundary_pair_valid[rows], radius, dt[rows],
                        external_heat=external_heat[rows])

    return by_support(fields['support'], call)
