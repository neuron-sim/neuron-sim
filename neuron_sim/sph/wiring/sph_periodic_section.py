"""Net transfers through periodic lattice sections on request: the ``query`` row of
``sph_periodic_section``.

``sim.query('sph_periodic_section', normal=..., box_size=..., center=None, history=None)`` counts the
crossings since the frame in ``history`` and integrates mass and momentum through the sections
with signed integer ``normal`` (S,3) or (E,S,3) in a box of ``box_size`` (3,) or (E,3). ``center``
(S,3) or (E,S,3) places the sections (the origin by default). Pass the returned ``history`` to the
next call; without one the call starts the record and every flux is zero.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.boundary.sph_periodic_section.static import FRAME

__all__ = ['entry']

_STATE = ('particle_id', 'generation', 'valid', 'pos', 'crossings', 'mass', 'vel')


def entry(sim, normal, box_size, center=None, history=None):
    """Transfers from ``history`` to the current SPH state; returns the operator's outputs."""
    current = sim.solver('sph').read(*_STATE)
    current['valid'] = current['valid'] & (current['mass'] > 0)
    pos = current['pos']
    nenv, dtype = len(pos), pos.dtype
    normal = np.asarray(normal)
    nsection = normal.shape[-2]
    center = np.zeros((nsection, 3), dtype) if center is None else np.asarray(center, dtype)
    current['center'] = np.broadcast_to(center, (nenv, nsection, 3)).copy()
    if history is None:
        history = {name: np.full_like(current[name], -1 if name in ('particle_id', 'generation') else 0)
                   for name in FRAME}
        history['center'] = current['center'].copy()
    return ops.run('sph_periodic_section', history, current, box_size, normal, device=sim._device)
