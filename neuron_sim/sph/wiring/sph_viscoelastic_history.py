"""Polymer stress before every step: the ``before`` row of ``sph_viscoelastic_history``.

The conformation tensors are the declared state ``conformation`` (E, N, 3, 3) and
``history_material`` (E, N, int32) (``Options(conformation=...)``). Pairs and densities come from
the frame the step starts from (``_frame.frame``); the first-endpoint kernel gradients of those pairs
are the Poly6 gradients the SPH step uses (``sph_fluid_step``'s ``_poly6``). The stress force is
applied by the operator as a velocity kick; the step then advances positions with it.

Constants, each a scalar or ``(E, N)``: ``modulus`` (Pa) and ``relaxation_time`` (s). The row writes
``conformation``, ``history_material`` and ``vel``.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.core.sph_fluid_step.reference import _poly6
from neuron_sim.sph.wiring._frame import frame
from neuron_sim.sph.wiring._groups import by_particle, by_support

__all__ = ['entry']


def entry(sim, conformation, history_material, dt, modulus, relaxation_time):
    """Advance the conformation and kick velocities for one step ``dt`` (E,).

    Each group of environments with one support radius is one call, with that radius as the kernel
    radius. ``material_id`` is the material whose history a particle carries. Returns the operator's
    outputs for the whole batch, ``history_material`` as int32.
    """
    fields = frame(sim)
    pos = fields['pos']
    shape, dtype = pos.shape[:2], pos.dtype
    modulus, relaxation_time = (by_particle(value, shape, dtype) for value in (modulus, relaxation_time))
    history = partial(ops.run, 'sph_viscoelastic_history', device=sim._device)

    def call(rows, radius):
        pair, flags = fields['pair'][rows], fields['pair_valid'][rows]
        env, slot = np.nonzero(flags)
        grad_i = np.zeros((*flags.shape, 3), dtype)
        grad_i[env, slot] = _poly6(pos[rows], fields['mass'][rows], fields['active'][rows], np.asarray(radius, dtype),
                                   env, pair[env, slot])[1]
        return history(pos[rows], fields['vel'][rows], fields['mass'][rows], fields['density'][rows],
                       fields['valid'][rows], pair, flags, grad_i, conformation[rows], history_material[rows],
                       fields['material_id'][rows], modulus[rows], relaxation_time[rows], dt[rows])

    result = by_support(fields['support'], call)
    result['history_material'] = result['history_material'].astype(np.int32)
    return result
