"""Tool glue of ``sph_periodic_remap``.

``sim.tool('sph_periodic_remap', target_pos=..., target_valid=..., box_size=..., periodic=...)``.

Remaps the current SPH particle cloud (positions, velocities, masses, particle ids) onto the
target samples inside a periodic box and returns the operator's mapping: the remapped cloud,
weights, ledgers and the neighborhood of the new samples. Environments are grouped by their
support radius, as the SPH step groups them. Sources are the active particles (valid, positive
finite mass).

``target_pos`` is ``(E, T, 3)`` or ``(T, 3)`` shared by every environment, ``target_valid`` ``(E, T)``
or ``(T,)``. The box is ``origin`` (default: the origin of the SPH ``Config``), ``box_size`` and the
xyz ``periodic`` flags. Nothing is written: the Cartesian SPH advance does not wrap positions.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.wiring._groups import by_support

__all__ = ['entry']


def entry(sim, target_pos, target_valid, box_size, periodic, origin=None):
    """Remap the current cloud onto ``target_pos`` in the box; returns the mapping of ``sph_periodic_remap``."""
    solver = sim.solver('sph')
    state = solver.read('pos', 'vel', 'mass', 'valid', 'particle_id', 'support')
    pos = state['pos']
    nenv = len(pos)
    origin = solver.options.config.origin if origin is None else origin
    active = state['valid'] & np.isfinite(state['mass']) & (state['mass'] > 0)
    target_valid = np.broadcast_to(np.asarray(target_valid, bool), (nenv, np.shape(target_valid)[-1]))
    target_pos = np.broadcast_to(np.asarray(target_pos, pos.dtype), (*target_valid.shape, 3))
    remap = partial(ops.run, 'sph_periodic_remap', device=sim._device)
    return by_support(state['support'], lambda rows, radius: remap(
        pos[rows], state['vel'][rows], state['mass'][rows], active[rows], state['particle_id'][rows], target_pos[rows],
        target_valid[rows], origin, box_size, periodic, radius))
