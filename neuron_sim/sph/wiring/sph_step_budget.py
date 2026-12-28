"""Stable time step and substep count on request: the ``query`` row of ``sph_step_budget``.

``sim.query('sph_step_budget')`` plans the SPH state's step ``dt`` (E,) for the current frame.
``max_substeps=N`` sets the budget that ``over_budget`` compares the substep count with; without it
there is no budget and ``over_budget`` is all false.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame

__all__ = ['entry']


def entry(sim, dt, max_substeps=None):
    """Limits of the current frame, with the inputs the SPH step uses.

    The kernel radius is the environment's support. The linear equation of state
    ``p = k (rho - rho0)`` gives the sound speed ``sqrt(k)`` from ``material_params[..., 1]``. The
    relative speed of a particle is its largest speed relative to a pair partner of the frame, its
    acceleration ``|total_force| / mass`` and its kinematic viscosity ``viscosity / density``.
    Particles of the frame that are not active impose no limit. ``max_substeps`` is advisory: it only
    sets ``over_budget``; ``None`` (the default) means no budget.
    """
    if max_substeps is None:
        max_substeps = int(np.iinfo(np.int64).max)
    fields = frame(sim)
    pos = fields['pos']
    shape, dtype = pos.shape[:2], pos.dtype
    active = fields['active']
    length = np.broadcast_to(fields['support'][:, None], shape).astype(dtype)
    sound_speed = np.sqrt(np.maximum(fields['material_params'][..., 1], 0))
    env, slot = np.nonzero(fields['pair_valid'])
    ends = fields['pair'][env, slot]
    speed = np.linalg.norm(fields['vel'][env, ends[:, 0]] - fields['vel'][env, ends[:, 1]], axis=-1)
    relative_speed = np.zeros(shape, dtype)
    for side in range(2):
        np.maximum.at(relative_speed, (env, ends[:, side]), speed.astype(dtype))
    acceleration = np.divide(np.linalg.norm(fields['total_force'], axis=-1), fields['mass'],
                             out=np.zeros(shape, dtype), where=active)
    viscosity = sim.solver('sph').options.config.viscosity
    kinematic = np.divide(dtype.type(viscosity), fields['density'], out=np.zeros(shape, dtype),
                          where=active & (fields['density'] > 0))
    return ops.run('sph_step_budget', length, np.where(active, sound_speed, 0), relative_speed, acceleration,
                   kinematic, active, dt, max_substeps, device=sim._device)
