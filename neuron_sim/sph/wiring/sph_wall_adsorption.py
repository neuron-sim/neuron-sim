"""Adsorption onto finite wall reservoirs after every step: the ``after`` row of ``sph_wall_adsorption``.

Constants: ``channel`` (the species channel of ``concentration``), ``capacity`` (scalar or
``(E, W)``) and ``adsorption_rate``, ``desorption_rate`` (scalars). Particles pair with the boundary
samples within the support radius; each sample belongs to the wall its ``wall_id`` names. The row
writes ``concentration`` and ``wall_inventory``.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.wiring._groups import by_support

__all__ = ['entry']


def entry(sim, concentration, boundary_pos, boundary_valid, wall_id, wall_inventory, dt, channel, capacity,
          adsorption_rate, desorption_rate):
    """Exchange channel ``channel`` with the wall inventories ``(E, W)`` for one step ``dt`` (E,).

    Positions, masses and flags are those the step left; each group of environments with one
    support radius is one call, with that radius as the smoothing length.
    """
    fields = sim.solver('sph').read('pos', 'mass', 'valid', 'support')
    pos = fields['pos']
    capacity = np.broadcast_to(np.asarray(capacity, pos.dtype), wall_inventory.shape)
    adsorption = partial(ops.run, 'sph_wall_adsorption', device=sim._device)

    def call(rows, radius):
        result = adsorption(pos[rows], fields['mass'][rows], concentration[rows][..., channel], fields['valid'][rows],
                            boundary_pos[rows], boundary_valid[rows], wall_id[rows], wall_inventory[rows],
                            capacity[rows], radius, adsorption_rate, desorption_rate, dt[rows])
        updated = concentration[rows]
        updated[..., channel] = result['concentration']
        return {'concentration': updated, 'wall_inventory': result['inventory']}

    return by_support(fields['support'], call)
