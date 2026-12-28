"""Field probes on request: the ``query`` row of ``sph_field_probes``.

``sim.query('sph_field_probes', probe_pos=..., radius=...)`` samples density, velocity and
temperature (and ``concentration`` when the SPH state carries it) at ``probe_pos`` (E,P,3) or
(P,3), with ``radius`` a scalar, (P,) or (E,P).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame

__all__ = ['entry']


def entry(sim, probe_pos, radius):
    """Probe the current frame; returns the operator's outputs."""
    fields = frame(sim)
    pos = fields['pos']
    probe_pos = np.asarray(probe_pos, pos.dtype)
    probe_pos = np.broadcast_to(probe_pos, (len(pos), *probe_pos.shape[-2:]))
    carried = dict(vel=fields['vel'], temperature=fields['temperature'])
    solver = sim.solver('sph')
    if 'concentration' in solver.fields:
        carried['concentration'] = solver.read('concentration')['concentration']
    return ops.run('sph_field_probes', pos, fields['mass'], fields['density'], fields['valid'], probe_pos, radius,
                   **carried, device=sim._device)
