"""Tool glue of ``sph_flux_control``: ``sim.tool('sph_flux_control', start=..., frame=..., ...)``.

Measures the SPH mass that crossed the inlet disks between an earlier frame and the current state
and returns the PI request for the next inlet mass (the operator's mapping: ``requested_mass``,
``history``, ``net_mass``, ``flux``, ...). Nothing is written; pass ``history`` back on the next call
and give the request to the inlet that executes it.

``start`` is the earlier frame as read with ``sim.solver('sph').read('pos', 'valid', 'particle_id')``
(``pos`` is required, the other two are optional), or its positions alone. A track is a slot that
is active (valid, positive finite mass, finite position) now, had a finite position at the start, was valid at the start and holds the same particle
then and now. The end positions and transport masses are the current state. ``dt`` is the time
between the two frames, by default the state's time step (one step). The disks (``center``,
``normal``, ``radius``), ``target``, ``frame``, ``applied_mass``, limits and gains are those of the
operator.

Each track is followed on the straight segment between its two positions, so under
``Options(advance='periodic')`` a particle wrapped across a face would seem to cross the whole box
and could hit a port it never reached. The tool raises ``NotImplementedError`` there.
"""

from collections.abc import Mapping

import numpy as np

from neuron_sim import ops

__all__ = ['entry']


def entry(sim, start, center, normal, radius, target, frame, applied_mass, lower, upper, kp, ki,
          history=None, reset=False, dt=None):
    """Measure one interval and return the mapping of ``sph_flux_control``."""
    solver = sim.solver('sph')
    if solver.options.advance == 'periodic':
        raise NotImplementedError("sph_flux_control follows particles on straight segments without minimum images; "
                                  "it is not available with Options(advance='periodic')")
    state = solver.read('pos', 'mass', 'valid', 'particle_id', 'dt')
    pos, mass = state['pos'], state['mass']
    start = dict(start) if isinstance(start, Mapping) else {'pos': start}
    start_pos = np.asarray(start['pos'], pos.dtype)
    tracks = state['valid'] & np.isfinite(mass) & (mass > 0) & np.isfinite(pos).all(axis=-1)
    if start_pos.shape == pos.shape:  # any other shape is refused by the operator
        tracks &= np.isfinite(start_pos).all(axis=-1)
    if 'valid' in start:
        tracks &= np.asarray(start['valid'], bool)
    if 'particle_id' in start:
        tracks &= np.asarray(start['particle_id']) == state['particle_id']
    return ops.run(
        'sph_flux_control', start_pos, pos, mass, tracks, center, normal, radius, target,
        state['dt'] if dt is None else dt, frame, applied_mass, lower, upper, kp, ki, history, reset, device=sim._device)
