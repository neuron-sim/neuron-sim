"""Partition-driven component transfer after every step: the ``after`` row of ``sph_phase_transfer``.

Constants: ``component`` (the channel of ``component_mass``), ``saturation`` (scalar or ``(E, N)``),
``partition`` (square matrix over material ids) and ``rate`` (scalar, 1/s). The operator builds its
own cross-material pairs. The row writes ``component_mass``.
"""

from functools import partial

from neuron_sim import ops
from neuron_sim.sph.wiring._groups import by_particle, by_support

__all__ = ['entry']


def entry(sim, component_mass, dt, component, saturation, partition, rate):
    """Transfer channel ``component`` of ``component_mass`` (E, N, C) for one step ``dt`` (E,).

    Positions, material ids, masses and flags are those the step left; each group of environments
    with one support radius is one call, with that radius as the smoothing length.
    """
    fields = sim.solver('sph').read('pos', 'material_id', 'mass', 'valid', 'support')
    pos = fields['pos']
    saturation = by_particle(saturation, pos.shape[:2], pos.dtype)
    transfer = partial(ops.run, 'sph_phase_transfer', device=sim._device)

    def call(rows, radius):
        result = transfer(pos[rows], fields['material_id'][rows], fields['mass'][rows], component_mass[rows],
                          saturation[rows], component, partition, radius, rate, dt[rows], fields['valid'][rows])
        return {'component_mass': result['component_mass']}

    return by_support(fields['support'], call)
