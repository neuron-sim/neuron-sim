"""Glue of ``sph_particle_shift``: particle shifting after each SPH step.

Evaluates the frame of the state the step left (``_frame.frame``) and, per group of
environments that share a support radius (``_groups.by_support``), runs ``sph_particle_shift`` on
the Sim's device (its kernel on ``"simulator"`` and ``"trainium"``) with the support as the kernel radius and the frame's pairs and
densities. Free-surface normals come from the color gradient of ``sph_surface_tension`` on the
same frame (zero tension, zero time step): particles whose gradient norm exceeds
``surface_threshold`` get the outward normal (minus the inward gradient), the others count as
interior. No particle is held fixed. Positions and velocities are written; the shifted
``density`` is a frame value and is only returned.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame, neighbor_lists
from neuron_sim.sph.wiring._groups import by_support

__all__ = ['entry']


def entry(sim, strength, max_shift, surface_threshold):
    """Return shifted ``pos``, Taylor-corrected ``vel`` and ``density``.

    strength           nonnegative scalar factor of -h² grad C.
    max_shift          largest shift length (m), a nonnegative scalar.
    surface_threshold  color-gradient norm (1/m) above which a particle is on the free surface.
    """
    fields = frame(sim)
    ids, flags = neighbor_lists(fields['pair'], fields['pair_valid'], fields['valid'].shape[1])
    tension = partial(ops.run, 'sph_surface_tension', device=sim._device)
    shift = partial(ops.run, 'sph_particle_shift', device=sim._device)

    def group(rows, radius):
        pos, vel, mass, density, valid = (fields[name][rows] for name in ('pos', 'vel', 'mass', 'density', 'valid'))
        color = tension(pos, vel, mass, density, ids[rows], flags[rows], radius, 0, 0, valid,
                        gradient_threshold=surface_threshold)
        normal = np.where(color['surface'][..., None], -color['gradient'], 0)
        result = shift(pos, vel, mass, density, radius, strength, max_shift, valid, np.zeros_like(valid),
                       fields['pair'][rows], fields['pair_valid'][rows], normal)
        return {name: result[name] for name in ('pos', 'vel', 'density')}

    return by_support(fields['support'], group)
