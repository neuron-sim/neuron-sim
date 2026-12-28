"""Glue of ``sph_vorticity``: vorticity confinement, before each SPH step.

Evaluates the current frame (``_frame.frame``) and, per group of environments that share a
support radius (``_groups.by_support``), runs ``sph_vorticity`` on the Sim's device (its kernel on
``"simulator"`` and ``"trainium"``) with the support as the kernel radius and the frame's pairs and densities. The operator kicks the
velocity over ``dt``; the step then advances positions with it.
"""

from functools import partial

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from neuron_sim.sph.wiring._groups import by_particle, by_support

__all__ = ['entry']


def entry(sim, dt, epsilon, fixed):
    """Return ``vel`` after the confinement kick over ``dt`` and the ``curl`` (E, N, 3).

    epsilon  confinement speed (m/s), a nonnegative scalar.
    fixed    bool, scalar or (E, N): particles that contribute but receive no kick.
    """
    fields = frame(sim)
    fixed = by_particle(fixed, fields['valid'].shape, bool)
    vorticity = partial(ops.run, 'sph_vorticity', device=sim._device)

    def group(rows, radius):
        result = vorticity(fields['pos'][rows], fields['vel'][rows], fields['mass'][rows], fields['density'][rows],
                           radius, epsilon, dt[rows], fields['valid'][rows], fixed[rows], fields['pair'][rows],
                           fields['pair_valid'][rows])
        return {'vel': result['vel'], 'curl': result['curl']}

    return by_support(fields['support'], group)
