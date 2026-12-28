"""Glue of ``sph_wetting``: contact-angle force at the fluid-wall contact line, before each SPH step.

Evaluates the current frame (``_frame.frame``), turns its pairs into directed neighbor lists
(``_frame.neighbor_lists``) and, per group of environments that share a support radius
(``_groups.by_support``), runs ``sph_wetting`` on the Sim's device (its kernel on ``"simulator"``
and ``"trainium"``) with the support as the kernel radius, the wall samples and boundary pairs of the SPH inputs, ``material_id`` as the
material and sample volumes ``boundary_mass / rest_density``. The contact force kicks the
velocity through the NumPy reference of ``sph_particle_step`` (velocity output only; that operator
has no kernel entry of its own, its device form is part of the fused step kernels); the step then
advances positions with it. The wall ``reaction`` is returned and not written. Needs wall
samples (``Config(nboundary=...)``).
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame, neighbor_lists
from neuron_sim.sph.wiring._groups import by_support

__all__ = ['entry']


def entry(sim, dt, boundary_pos, boundary_mass, boundary_valid, wall_id, boundary_pair, boundary_pair_valid,
          surface_tension, contact_angle, rest_density):
    """Return ``vel`` after the contact-line kick over ``dt`` and the wall ``reaction`` (E, W, 3).

    surface_tension  sigma (N/m), a nonnegative scalar.
    contact_angle    (W, M) radians through the liquid, per local wall and material id.
    rest_density     kg/m³ that turns ``boundary_mass`` into sample volume; scalar or (E, B).
    """
    if not sim.solver('sph').options.config.nboundary:
        raise ValueError('sph_wetting needs wall samples: Config(nboundary=..., nwall=..., nboundary_pair=...)')
    fields = frame(sim)
    dtype = fields['mass'].dtype
    volume = (boundary_mass / np.asarray(rest_density, dtype)).astype(dtype)
    ids, flags = neighbor_lists(fields['pair'], fields['pair_valid'], fields['valid'].shape[1])
    wetting = partial(ops.run, 'sph_wetting', device=sim._device)
    advance = ops.reference('sph_particle_step')

    def group(rows, radius):
        pos, vel, mass, valid = (fields[name][rows] for name in ('pos', 'vel', 'mass', 'valid'))
        result = wetting(pos, mass, fields['density'][rows], valid, fields['material_id'][rows], ids[rows],
                         flags[rows], boundary_pos[rows], volume[rows], boundary_valid[rows], wall_id[rows],
                         boundary_pair[rows], boundary_pair_valid[rows], radius, surface_tension, contact_angle)
        _, kicked, _ = advance(pos, vel, mass, result['force'], 0, dt[rows], valid)
        return {'vel': kicked, 'reaction': result['reaction']}

    return by_support(fields['support'], group)
