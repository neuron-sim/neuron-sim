"""Implicit SPH heat conduction after every step: the ``after`` row of ``sph_implicit_heat``.

Constants as for ``sph_heat_transport`` (``conductivity``, ``heat_capacity``, ``fixed``,
``boundary_heat_rate``, each a scalar or ``(E, N)``) plus ``iterations``, the number of relaxation
sweeps. The row writes ``temperature``.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from neuron_sim.sph.wiring._groups import by_particle, by_support

__all__ = ['entry']


def entry(sim, dt, conductivity, heat_capacity, fixed, boundary_heat_rate, iterations):
    """Conduct heat implicitly for one step ``dt`` (E,) over the pairs of the current frame.

    Pairs, densities and positions are those of ``frame(sim)``, the frame the step left; each group
    of environments with one support radius is one call, with that radius as the kernel radius.
    Returns the operator's outputs for the whole batch.
    """
    fields = frame(sim)
    pos = fields['pos']
    shape, dtype = pos.shape[:2], pos.dtype
    conductivity, heat_capacity, boundary_heat_rate = (
        by_particle(value, shape, dtype) for value in (conductivity, heat_capacity, boundary_heat_rate))
    fixed = by_particle(fixed, shape, bool)
    conduct = partial(ops.run, 'sph_implicit_heat', device=sim._device)

    def call(rows, radius):
        return conduct(pos[rows], fields['mass'][rows], fields['density'][rows], fields['temperature'][rows],
                       conductivity[rows], heat_capacity[rows], radius, np.asarray(dt)[rows], fields['valid'][rows],
                       fields['pair'][rows], fields['pair_valid'][rows], fixed[rows], boundary_heat_rate[rows],
                       iterations)

    return by_support(fields['support'], call)
