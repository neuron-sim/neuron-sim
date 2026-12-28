"""Glue of ``sph_viscous_heat``: viscous work turned into heat, before each SPH step.

Evaluates the current frame (``_frame.frame``): its ``viscous_pair`` forces are the physical
fluid-fluid viscous forces the step applies, at the velocity the step starts from. Runs
``sph_viscous_heat`` on the Sim's device (its kernel on ``"simulator"`` and ``"trainium"``) with them over ``dt`` and writes the temperature. Wall
viscous forces are not pair forces of the frame and add no heat. Switch it on after the terms
that kick the velocity, so the frame sees the velocity the step uses. The frame's viscous pair
forces are those of the default advance (constant viscosity on the summation density over the
shared support); ``Options.attach`` refuses the variants that apply other ones
(``solver.TERM_EXCLUDES``).
"""

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from neuron_sim.sph.wiring._groups import by_particle

__all__ = ['entry']


def entry(sim, dt, heat_capacity):
    """Return the heated ``temperature`` and ``internal_energy_change`` (J), both (E, N).

    heat_capacity  total heat capacity per particle (J/K), positive, scalar or (E, N).
    """
    fields = frame(sim)
    capacity = by_particle(heat_capacity, fields['mass'].shape, fields['mass'].dtype)
    result = ops.run('sph_viscous_heat', fields['vel'], fields['viscous_pair'], fields['temperature'], capacity, dt,
                     fields['valid'], fields['pair'], fields['pair_valid'], device=sim._device)
    return {'temperature': result['temperature'], 'internal_energy_change': result['internal_energy_change']}
