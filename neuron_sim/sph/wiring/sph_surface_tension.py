"""Glue of ``sph_surface_tension``: continuum surface tension, before each SPH step.

Evaluates the current frame (``_frame.frame``), turns its pairs into directed neighbor lists
(``_frame.neighbor_lists``) and, per group of environments that share a support radius
(``_groups.by_support``), runs ``sph_surface_tension`` on the Sim's device (its kernel on
``"simulator"`` and ``"trainium"``) with the support as the kernel radius. Only the velocity it returns is written; the step advances positions with
it.
"""

from functools import partial

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame, neighbor_lists
from neuron_sim.sph.wiring._groups import by_support

__all__ = ['entry']


def entry(sim, dt, surface_tension):
    """Return ``vel`` after the surface-tension kick over ``dt`` and the ``curvature`` (E, N).

    surface_tension  sigma (N/m), a nonnegative scalar.
    """
    fields = frame(sim)
    ids, flags = neighbor_lists(fields['pair'], fields['pair_valid'], fields['valid'].shape[1])
    tension = partial(ops.run, 'sph_surface_tension', device=sim._device)

    def group(rows, radius):
        result = tension(fields['pos'][rows], fields['vel'][rows], fields['mass'][rows], fields['density'][rows],
                         ids[rows], flags[rows], radius, surface_tension, dt[rows], fields['valid'][rows])
        return {'vel': result['vel'], 'curvature': result['curvature']}

    return by_support(fields['support'], group)
