"""Heat and species transport across the periodic box after every step: the ``after`` row of ``sph_periodic_transport``.

Acts with ``Options(advance='periodic')`` and needs ``concentration``. Constants: ``conductivity``
(W/(m K)) and ``heat_capacity`` (J/K per particle), each a scalar or ``(E, N)``, and ``diffusivity``
(scalar or ``(S,)``). The row writes ``temperature``, ``concentration`` and the ledger
``cumulative_exchange``.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.wiring._groups import by_particle, by_support

__all__ = ['entry']

STATE = ('pos', 'vel', 'mass', 'valid', 'material_params', 'support')


def entry(sim, temperature, concentration, cumulative_exchange, dt, conductivity, heat_capacity, diffusivity):
    """Transport heat and mass fractions for one step ``dt`` (E,) in the box of the SPH Config.

    Densities are those of ``sph_periodic_step`` at ``dt = 0`` on the state the step left (minimum-image
    pairs at the support radius, nothing advanced); each group of environments with one support radius
    is one call of both operators, with that radius as the smoothing length.
    """
    solver = sim.solver('sph')
    config = solver.options.config
    state = solver.read(*STATE)
    pos = state['pos']
    conductivity = by_particle(conductivity, pos.shape[:2], pos.dtype)
    heat_capacity = by_particle(heat_capacity, pos.shape[:2], pos.dtype)
    box = (config.origin, config.box_size, config.periodic)
    evaluate = partial(ops.run, 'sph_periodic_step', device=sim._device)
    transport = partial(ops.run, 'sph_periodic_transport', device=sim._device)

    def call(rows, radius):
        params = state['material_params'][rows]
        density = evaluate(pos[rows], state['vel'][rows], state['mass'][rows], state['valid'][rows], *box, radius,
                           params[..., 0], params[..., 1], 0, np.zeros(int(rows.sum()), pos.dtype),
                           eos='linear')['density']
        return transport(pos[rows], state['mass'][rows], density, temperature[rows], conductivity[rows],
                         heat_capacity[rows], concentration[rows], state['valid'][rows], *box, radius, diffusivity,
                         dt[rows], cumulative_exchange=cumulative_exchange[rows])

    return by_support(state['support'], call)
