"""Thermal and solutal capillary stress after every step: the ``after`` row of ``sph_solutal_capillary``.

Interface transfer of one species channel and the capillary stress of a two-phase interface, both
from the state the step left. Constants: ``channel`` (the species channel of ``concentration``),
``diffusivity`` (scalar) and ``tension``, ``temperature_slope``, ``concentration_slope`` (scalar or
``(E,)``). ``material_id`` is the phase, 0 or 1 for valid particles. The row writes ``vel`` and
``concentration``.
"""

from functools import partial

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from neuron_sim.sph.wiring._groups import by_environment, by_support

__all__ = ['entry']


def entry(sim, vel, temperature, concentration, dt, channel, diffusivity, tension, temperature_slope,
          concentration_slope):
    """Advance velocity and channel ``channel`` for one step ``dt`` (E,) on the current frame.

    Pairs, densities and positions are those of ``frame(sim)``, the frame the step left; each group
    of environments with one support radius is one call, with that radius as the smoothing length.
    """
    fields = frame(sim)
    pos = fields['pos']
    nenv, dtype = len(pos), pos.dtype
    tension, temperature_slope, concentration_slope = (
        by_environment(value, nenv, dtype) for value in (tension, temperature_slope, concentration_slope))
    capillary = partial(ops.run, 'sph_solutal_capillary', device=sim._device)

    def call(rows, radius):
        result = capillary(pos[rows], vel[rows], fields['mass'][rows], fields['density'][rows],
                           fields['material_id'][rows], temperature[rows], concentration[rows][..., channel], radius,
                           diffusivity, tension[rows], temperature_slope[rows], concentration_slope[rows], dt[rows],
                           fields['valid'][rows], fields['pair'][rows], fields['pair_valid'][rows])
        updated = concentration[rows]
        updated[..., channel] = result['concentration']
        return {'vel': result['vel'], 'concentration': updated}

    return by_support(fields['support'], call)
