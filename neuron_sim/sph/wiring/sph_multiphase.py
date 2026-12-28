"""Glue of ``sph_multiphase``: interface pressure between two fluid phases, before each SPH step.

Evaluates the current frame (``_frame.frame``) and, per group of environments that share a
support radius (``_groups.by_support``), runs ``sph_multiphase`` on the Sim's device (its kernel
on ``"simulator"`` and ``"trainium"``) with the support as the kernel radius, the frame's pairs and densities and ``material_id`` as the
phase indicator (0 or 1 for valid particles). The operator kicks the velocity over ``dt``; the
step then advances positions with it.
"""

from functools import partial

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from neuron_sim.sph.wiring._groups import by_support

__all__ = ['entry']


def entry(sim, dt, pair_coefficient):
    """Return ``vel`` after the interface kick over ``dt``.

    pair_coefficient  shared interface pressure p_01 (Pa), a nonnegative scalar.
    """
    fields = frame(sim)
    multiphase = partial(ops.run, 'sph_multiphase', device=sim._device)

    def group(rows, radius):
        result = multiphase(fields['pos'][rows], fields['vel'][rows], fields['mass'][rows], fields['density'][rows],
                            fields['material_id'][rows], radius, pair_coefficient, dt[rows], fields['valid'][rows],
                            fields['pair'][rows], fields['pair_valid'][rows])
        return {'vel': result['vel']}

    return by_support(fields['support'], group)
