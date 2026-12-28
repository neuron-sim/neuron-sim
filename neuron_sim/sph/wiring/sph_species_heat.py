"""Species diffusion with the heat it carries, then conduction, after every step: the ``after`` row of
``sph_species_heat``.

Constants: ``specific_heat`` (``(S,)``, J/kg/K), ``conductivity`` and ``fixed`` (scalar or
``(E, N)``; ``fixed`` pins temperature only) and ``diffusivity`` (scalar or ``(S,)``). The row writes
``concentration`` and ``temperature``.
"""

from functools import partial

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from neuron_sim.sph.wiring._groups import by_particle, by_support

__all__ = ['entry']


def entry(sim, concentration, temperature, dt, specific_heat, conductivity, diffusivity, fixed):
    """Advance the mass fractions ``(E, N, S)`` and temperature for one step ``dt`` (E,) on the current frame.

    Pairs, densities and positions are those of ``frame(sim)``, the frame the step left; each group
    of environments with one support radius is one call, with that radius as the smoothing length.
    """
    fields = frame(sim)
    pos = fields['pos']
    shape = pos.shape[:2]
    conductivity = by_particle(conductivity, shape, pos.dtype)
    fixed = by_particle(fixed, shape, bool)
    species_heat = partial(ops.run, 'sph_species_heat', device=sim._device)

    def call(rows, radius):
        result = species_heat(pos[rows], fields['mass'][rows], fields['density'][rows], concentration[rows],
                              specific_heat, temperature[rows], conductivity[rows], radius, diffusivity, dt[rows],
                              fields['valid'][rows], fields['pair'][rows], fields['pair_valid'][rows], fixed[rows])
        return {'concentration': result['concentration'], 'temperature': result['temperature']}

    return by_support(fields['support'], call)
