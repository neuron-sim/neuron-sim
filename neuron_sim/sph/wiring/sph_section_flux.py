"""Transfers through a planar section on request: the ``query`` row of ``sph_section_flux``.

``sim.query('sph_section_flux', center=..., half_edges=..., heat_capacity=..., start=None,
concentration=None)`` measures what crossed the section ``center + uv @ half_edges`` (``center``
(3,) or (E,3), ``half_edges`` (2,3) or (E,2,3), |uv| <= 1) between the frame ``start`` and the
current SPH state. ``heat_capacity`` is the total J/K of a particle, a scalar or (E,N).
``concentration`` (E,N,C) defaults to the SPH state's when it carries one, else one zero channel.
The result adds ``frame``, the current frame with the section center: pass it as ``start`` of the
next call, so the section moves from its center then to the new one. Without ``start`` nothing
has crossed.

Each particle is followed on the straight segment between its two positions, so under
``Options(advance='periodic')`` a particle wrapped across a face would seem to cross the whole box.
The query raises ``NotImplementedError`` there; count transfers in the box with
``sph_periodic_section``.
"""

import numpy as np

from neuron_sim import ops

__all__ = ['entry']

_STATE = ('pos', 'vel', 'mass', 'temperature', 'valid', 'particle_id')


def entry(sim, center, half_edges, heat_capacity, start=None, concentration=None):
    """Transfers from ``start`` to the current SPH state; returns the operator's outputs and ``frame``."""
    solver = sim.solver('sph')
    if solver.options.advance == 'periodic':
        raise NotImplementedError("sph_section_flux follows particles on straight segments without minimum images; "
                                  "it is not available with Options(advance='periodic'). Count transfers in the "
                                  "periodic box with sph_periodic_section")
    end = solver.read(*_STATE)
    end['valid'] = end['valid'] & (end['mass'] > 0)
    pos = end['pos']
    shape, dtype = pos.shape[:2], pos.dtype
    if concentration is None and 'concentration' in solver.fields:
        concentration = solver.read('concentration')['concentration']
    if concentration is None:
        concentration = np.zeros((*shape, 1), dtype)
    concentration = np.asarray(concentration, dtype)
    end['concentration'] = concentration.reshape(*shape, -1)
    end['heat_capacity'] = np.broadcast_to(np.asarray(heat_capacity, dtype), shape).copy()
    end['center'] = np.broadcast_to(np.asarray(center, dtype), (shape[0], 3)).copy()
    if start is None:
        start = end
    result = ops.run('sph_section_flux', start, end, start.get('center', end['center']), end['center'], half_edges,
                     device=sim._device)
    return {**result, 'frame': end}
