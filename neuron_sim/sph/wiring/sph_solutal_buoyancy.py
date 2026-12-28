"""Solute diffusion with solutal buoyancy after every step: the ``after`` row of ``sph_solutal_buoyancy``.

Constants: ``channel`` (the species channel of ``concentration``), ``diffusivity`` (scalar),
``reference_concentration`` and ``solutal_coefficient`` (scalar or ``(E, N)``) and ``gravity``
(``(3,)`` or ``(E, 3)``). The reference density is the rest density ``material_params[..., 0]``; the
background acceleration is zero, because the step has already applied every other force. The row
writes ``concentration`` and ``vel``; the operator's positions are not written, the step moves the
particles.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from neuron_sim.sph.wiring._groups import by_particle, by_support

__all__ = ['entry']


def entry(sim, vel, concentration, dt, channel, diffusivity, reference_concentration, solutal_coefficient, gravity):
    """Diffuse channel ``channel`` and apply its buoyancy for one step ``dt`` (E,) on the current frame.

    Pairs, densities and positions are those of ``frame(sim)``, the frame the step left; each group
    of environments with one support radius is one call, with that radius as the smoothing length.
    """
    fields = frame(sim)
    pos = fields['pos']
    shape, dtype = pos.shape[:2], pos.dtype
    reference_concentration, solutal_coefficient = (
        by_particle(value, shape, dtype) for value in (reference_concentration, solutal_coefficient))
    gravity = np.broadcast_to(np.asarray(gravity, dtype), (len(pos), 3))
    rest = fields['material_params'][..., 0]
    buoyancy = partial(ops.run, 'sph_solutal_buoyancy', device=sim._device)

    def call(rows, radius):
        result = buoyancy(pos[rows], vel[rows], fields['mass'][rows], fields['valid'][rows], fields['density'][rows],
                          concentration[rows][..., channel], radius, diffusivity, fields['pair'][rows],
                          fields['pair_valid'][rows], reference_concentration[rows], rest[rows],
                          solutal_coefficient[rows], gravity[rows], np.zeros_like(vel[rows]), dt[rows])
        updated = concentration[rows]
        updated[..., channel] = result['concentration']
        return {'concentration': updated, 'vel': result['vel']}

    return by_support(fields['support'], call)
