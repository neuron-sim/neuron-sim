"""Connected fluid components on request: the ``query`` row of ``sph_component_tracking``.

``sim.query('sph_component_tracking', history=None, surface_weight=None)`` returns the operator's
outputs for the current frame. Pass the returned ``history`` to the next call to keep component
identities across frames.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.wiring import sph_surface_exchange
from neuron_sim.sph.wiring._frame import frame

__all__ = ['entry']


def entry(sim, history=None, surface_weight=None):
    """Components of the pair graph of the current frame, over the particles of positive mass.

    ``surface_weight`` (E,N) defaults to the exposed free-surface particles of
    ``sph_surface_exchange`` on the same frame (each counts one).
    """
    fields = frame(sim)
    pos = fields['pos']
    nenv, dtype = len(pos), pos.dtype
    if surface_weight is None:
        surface_weight = sph_surface_exchange.evaluate(sim, fields, 0, 1, 0, 0, 0, np.zeros(nenv, dtype))['exposed']
    particle_id = sim.solver('sph').read('particle_id')['particle_id']
    return ops.run(
        'sph_component_tracking', pos, fields['vel'], fields['mass'], surface_weight, particle_id, fields['active'],
        fields['pair'], fields['pair_valid'], history=history, device=sim._device)
