"""Glue of ``sph_thermocapillary``: Marangoni traction along a two-phase interface, before each SPH step.

Evaluates the current frame (``_frame.frame``) and, per group of environments that share a
support radius (``_groups.by_support``), runs ``sph_thermocapillary`` on the Sim's device (its
kernel on ``"simulator"`` and ``"trainium"``) with the support as the kernel radius, the frame's pairs and densities, ``material_id`` as the
phase indicator (0 or 1 for valid particles) and the particle temperatures. Only the velocity it
returns is written; the step advances positions with it.
"""

from functools import partial

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from neuron_sim.sph.wiring._groups import by_environment, by_support

__all__ = ['entry']


def entry(sim, dt, tension_slope):
    """Return ``vel`` after the thermocapillary kick over ``dt``.

    tension_slope  d(sigma)/dT (N/(m K)), scalar or (E,).
    """
    fields = frame(sim)
    slope = by_environment(tension_slope, len(dt), fields['mass'].dtype)
    thermocapillary = partial(ops.run, 'sph_thermocapillary', device=sim._device)

    def group(rows, radius):
        result = thermocapillary(fields['pos'][rows], fields['vel'][rows], fields['mass'][rows],
                                 fields['density'][rows], fields['material_id'][rows], fields['temperature'][rows],
                                 radius, slope[rows], dt[rows], fields['valid'][rows], fields['pair'][rows],
                                 fields['pair_valid'][rows])
        return {'vel': result['vel']}

    return by_support(fields['support'], group)
