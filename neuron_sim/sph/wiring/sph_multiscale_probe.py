"""Field and gradient probes on request: the ``query`` row of ``sph_multiscale_probe``.

``sim.query('sph_multiscale_probe', field=..., probe_pos=..., radius=...)`` samples one particle
field and its gradient at ``probe_pos`` (E,P,3) or (P,3). ``field`` is the name of an SPH field or
of a field of the current frame (``density``, ``pressure``, ...), or an ``(E, N, ...)`` array. The field
must be per particle, ``(E, N, ...)``: a per-environment field (``support``, ``dt``, ``count``, ...) or a
pair field (``pair``, ``pair_valid``, ...) is refused with ``ValueError``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame

__all__ = ['entry']


def entry(sim, field, probe_pos, radius):
    """Probe ``field`` on the current frame with the particles' smoothing lengths.

    ``value`` has the field's trailing axes after (E,P), ``gradient`` one more axis of 3.
    """
    fields = frame(sim)
    pos = fields['pos']
    nenv, nparticle = pos.shape[:2]
    if isinstance(field, str):
        values = fields[field] if field in fields else sim.solver('sph').read(field)[field]
    else:
        values = field
    values = np.asarray(values)
    if values.shape[:2] != (nenv, nparticle):
        name = f' {field!r}' if isinstance(field, str) else ''
        raise ValueError(f'sph_multiscale_probe: field{name} must be per particle (E, N, ...) = '
                         f'({nenv}, {nparticle}, ...), got shape {values.shape}')
    tail = values.shape[2:]
    probe_pos = np.asarray(probe_pos, pos.dtype)
    probe_pos = np.broadcast_to(probe_pos, (nenv, *probe_pos.shape[-2:]))
    result = ops.run(
        'sph_multiscale_probe', pos, fields['mass'], fields['density'], fields['valid'], fields['smoothing_length'],
        values.reshape(nenv, nparticle, -1), probe_pos, radius, device=sim._device)
    shape = probe_pos.shape[:2]
    return {**result, 'value': result['value'].reshape(*shape, *tail),
            'gradient': result['gradient'].reshape(*shape, *tail, 3)}
