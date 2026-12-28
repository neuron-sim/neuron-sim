"""Heat exchange with the walls in relaxed sweeps after every step: the ``after`` row of ``sph_moving_wall_heat``.

The alternative to ``sph_wall_heat`` on the same declared state ``wall_temperature`` (E, W)
(``Options(wall_temperature=...)``). Every particle within the support radius of a wall sample
exchanges with it; the boundary pairs are not used.

Constants: ``heat_capacity`` (total J/K of a particle, scalar or ``(E, N)``), ``rest_density``
(kg/m³ that turns ``boundary_mass`` into sample volume, scalar or ``(E, B)``), per wall (scalar,
``(W,)`` or ``(E, W)``) ``wall_capacity`` (J/K), ``wall_conductivity`` (W/m/K) and ``wall_fixed``
(walls that keep their temperature), and ``iterations`` (sweeps per step). Every wall takes part.
The row writes ``temperature`` and ``wall_temperature``; the heat supplied to fixed walls is
returned and not booked in ``wall_external_heat``.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from neuron_sim.sph.wiring._groups import by_particle, by_support
from neuron_sim.sph.wiring.sph_wall_heat import volumes, walls

__all__ = ['entry']


def entry(sim, boundary_pos, boundary_mass, boundary_valid, wall_id, wall_temperature, dt, heat_capacity,
          rest_density, wall_capacity, wall_conductivity, wall_fixed, iterations):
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
    fixed, wall_valid = walls(wall_fixed, shape, bool), np.ones(shape, bool)
    exchange = partial(ops.run, 'sph_moving_wall_heat', device=sim._device)

    def call(rows, radius):
        return exchange(pos[rows], fields['temperature'][rows], heat_capacity[rows], volume[rows],
                        fields['active'][rows], boundary_pos[rows], boundary_volume[rows], boundary_valid[rows],
                        wall_id[rows], wall_temperature[rows], capacity[rows], conductivity[rows], fixed[rows],
                        wall_valid[rows], dt[rows], radius, int(iterations))

    return by_support(fields['support'], call)
