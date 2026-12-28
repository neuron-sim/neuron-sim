"""Glue of ``sph_compression_loss``: artificial viscosity on approaching pairs, before each SPH step.

Evaluates the current frame (``_frame.frame``) and, per group of environments that share a
support radius (``_groups.by_support``), runs ``sph_compression_loss`` on the Sim's device (its
kernel on ``"simulator"`` and ``"trainium"``) with the support as the kernel radius and the frame's
pairs and densities. Its force kicks the
velocity through the NumPy reference of ``sph_particle_step`` (velocity output only; that operator
has no kernel entry of its own, its device form is part of the fused step kernels); the step then
advances positions with the kicked velocity. ``alpha`` and ``beta`` keep the operator's
defaults. The heat it dissipates, the specific heating ``internal_energy_rate`` (W/kg) times
``mass`` and ``dt``, raises the temperature of each valid particle by that energy over the
constant ``heat_capacity`` (total J/K of a particle, as for ``sph_viscous_heat``). The row writes
``vel`` and ``temperature``; ``internal_energy_rate`` is also returned.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from neuron_sim.sph.wiring._groups import by_particle, by_support

__all__ = ['entry']


def entry(sim, dt, sound_speed, heat_capacity):
    """Return ``vel`` kicked by the artificial viscosity over ``dt``, the heated ``temperature`` and the rate.

    sound_speed    m/s, scalar or (E, N).
    heat_capacity  total heat capacity per particle (J/K), positive, scalar or (E, N).
    """
    fields = frame(sim)
    shape, dtype = fields['mass'].shape, fields['mass'].dtype
    sound = by_particle(sound_speed, shape, dtype)
    capacity = by_particle(heat_capacity, shape, dtype)
    if not (np.isfinite(capacity).all() and (capacity > 0).all()):
        raise ValueError('sph_compression_loss: heat_capacity must be finite and positive')
    loss = partial(ops.run, 'sph_compression_loss', device=sim._device)
    advance = ops.reference('sph_particle_step')

    def group(rows, radius):
        pos, vel, mass, valid = (fields[name][rows] for name in ('pos', 'vel', 'mass', 'valid'))
        result = loss(pos, vel, mass, fields['density'][rows], radius, sound[rows], valid, fields['pair'][rows],
                      fields['pair_valid'][rows])
        _, kicked, _ = advance(pos, vel, mass, result['force'], 0, dt[rows], valid)
        rate = result['internal_energy_rate']
        heat = np.where(valid, rate * mass * dt[rows][:, None] / capacity[rows], 0)
        temperature = (fields['temperature'][rows] + heat).astype(fields['temperature'].dtype)
        return {'vel': kicked, 'temperature': temperature, 'internal_energy_rate': rate}

    return by_support(fields['support'], group)
