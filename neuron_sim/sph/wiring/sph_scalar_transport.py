"""Diffusion of every species channel after every step: the ``after`` row of ``sph_scalar_transport``.

Constants: ``diffusivity`` (scalar or ``(S,)``) and ``fixed`` (scalar or ``(E, N)``, reservoir
particles that keep their fractions). The row writes ``concentration`` and the ledger
``cumulative_exchange``.
"""

from functools import partial

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from neuron_sim.sph.wiring._groups import by_particle, by_support

__all__ = ['entry']


def entry(sim, concentration, cumulative_exchange, dt, diffusivity, fixed):
    """Transport the mass fractions ``(E, N, S)`` for one step ``dt`` (E,) over the pairs of the current frame.

    Pairs, densities and positions are those of ``frame(sim)``, the frame the step left; each group
    of environments with one support radius is one call, with that radius as the smoothing length.
    """
    fields = frame(sim)
    pos = fields['pos']
    fixed = by_particle(fixed, pos.shape[:2], bool)
    transport = partial(ops.run, 'sph_scalar_transport', device=sim._device)

    def call(rows, radius):
        return transport(pos[rows], fields['mass'][rows], fields['density'][rows], concentration[rows], radius,
                         diffusivity, dt[rows], fields['valid'][rows], fields['pair'][rows],
                         fields['pair_valid'][rows], fixed=fixed[rows],
                         cumulative_exchange=cumulative_exchange[rows])

    return by_support(fields['support'], call)
