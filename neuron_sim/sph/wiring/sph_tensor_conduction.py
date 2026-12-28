"""Anisotropic heat conduction after every step: the ``after`` row of ``sph_tensor_conduction``.

The conductivity tensor of each particle is the declared state ``principal`` (E, N, 3) and
``rotation`` (E, N, 3, 3) (``Options(conductivity_tensor=...)``). Constant: ``heat_capacity``
(total J/K of a particle), a scalar or ``(E, N)``. The row writes ``temperature``.
"""

from functools import partial

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from neuron_sim.sph.wiring._groups import by_particle, by_support

__all__ = ['entry']


def entry(sim, principal, rotation, dt, heat_capacity):
    """Conduct heat for one step ``dt`` (E,) over the pairs of the current frame.

    Pairs, densities, positions and temperatures are those of ``frame(sim)``, the frame the step
    left; each group of environments with one support radius is one call, with that radius as the
    kernel radius. Returns the operator's outputs for the whole batch.
    """
    fields = frame(sim)
    pos = fields['pos']
    heat_capacity = by_particle(heat_capacity, pos.shape[:2], pos.dtype)
    conduct = partial(ops.run, 'sph_tensor_conduction', device=sim._device)

    def call(rows, radius):
        return conduct(pos[rows], fields['mass'][rows], fields['density'][rows], fields['temperature'][rows],
                       principal[rows], rotation[rows], heat_capacity[rows], radius, dt[rows], fields['valid'][rows],
                       fields['pair'][rows], fields['pair_valid'][rows])

    return by_support(fields['support'], call)
