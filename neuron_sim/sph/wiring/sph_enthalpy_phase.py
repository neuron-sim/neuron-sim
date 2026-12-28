"""Melting and solidification after every step: the ``after`` row of ``sph_enthalpy_phase``.

Constants, each a scalar or ``(E, N)``: ``specific_heat`` (J/(kg K)), ``solidus`` and ``liquidus``
(K), ``latent_heat`` (J/kg), ``conductivity`` (W/m/K), ``solid_viscosity`` and ``liquid_viscosity``.
The row writes ``enthalpy`` (total J per particle) and ``vel``; the derived temperature and liquid
fraction are returned and not written.
"""

from functools import partial

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from neuron_sim.sph.wiring._groups import by_particle, by_support

__all__ = ['entry']


def entry(sim, enthalpy, dt, specific_heat, solidus, liquidus, latent_heat, conductivity, solid_viscosity,
          liquid_viscosity):
    """Conduct enthalpy and drag velocities for one step ``dt`` (E,) over the pairs of the current frame.

    Pairs, densities, positions and velocities are those of ``frame(sim)``, the frame the step left;
    each group of environments with one support radius is one call, with that radius as the kernel
    radius. Returns the operator's outputs for the whole batch.
    """
    fields = frame(sim)
    pos = fields['pos']
    shape, dtype = pos.shape[:2], pos.dtype
    materials = [by_particle(value, shape, dtype) for value in (
        specific_heat, solidus, liquidus, latent_heat, conductivity, solid_viscosity, liquid_viscosity)]
    phase = partial(ops.run, 'sph_enthalpy_phase', device=sim._device)

    def call(rows, radius):
        return phase(pos[rows], fields['vel'][rows], fields['mass'][rows], fields['density'][rows], enthalpy[rows],
                     *(value[rows] for value in materials), radius, dt[rows], fields['valid'][rows],
                     fields['pair'][rows], fields['pair_valid'][rows])

    return by_support(fields['support'], call)
