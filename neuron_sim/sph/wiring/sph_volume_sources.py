"""Point sources and sinks after every step: the ``after`` row of ``sph_volume_sources``.

The sources are the declared state ``source_pos``, ``source_mass_rate``, ``source_vel``,
``source_temperature``, ``source_specific_heat`` and ``source_valid`` (E, S, ...)
(``Options(sources=...)``); write them through ``sim.solver('sph')`` to move or change a source.
Each source spreads over the active particles within the support radius of its environment.
With ``Options(advance='periodic')`` the source-particle offsets take minimum images in the box of
the SPH ``Config``, so a source near a periodic face spreads over the particles on both sides. The
operator runs on the Sim's device (the periodic form included): on ``"cpu"`` its NumPy reference, on
``"simulator"`` and ``"trainium"`` its kernel.

Constants: ``heat_capacity`` (total J/K of a particle, scalar or ``(E, N)``), ``min_mass`` (kg a
sink leaves in a particle, scalar or ``(E, N)``) and the optional ``source_latent_heat`` (J/kg the
injected fluid carries on top of its sensible heat, scalar or ``(E, S)``, default 0; see below).
The row writes ``mass``, ``vel``, ``temperature``, ``valid`` (a particle drained to zero mass is
no longer valid) and the ledger ``source_applied_mass`` (``cumulative_applied_mass``: kg applied by
each source since the start, positive into the fluid). The updated heat capacities are returned
and not written.

The declared per-particle term state follows the mass in the same call (``wiring._carry``):

- a sink takes fluid in the particle's state, so the amounts (``enthalpy``, ``component_mass`` and
  the ledgers ``cumulative_heat`` and ``cumulative_exchange``) shrink with the mass that stays,
  and the values per unit mass are unchanged;
- the injected fluid carries no species, no dissolved component, no ledger and an identity
  conformation: ``concentration`` becomes ``c * m_kept / m_new`` and ``conformation`` the mass
  average with the identity, so the species mass is conserved;
- the injected fluid brings to ``enthalpy`` (total J per particle, ``H = m (c T + L f)`` of
  ``sph_enthalpy_phase``) the heat the operator books: each transferred amount times
  ``source_specific_heat * source_temperature``, plus ``source_latent_heat`` per kg. For liquid
  fed into a melt, set ``source_latent_heat`` to the ``latent_heat`` of ``sph_enthalpy_phase``;
- the conductivity tensor and ``history_material`` stay as they are;
- a slot drained this step holds the vacant value (zero, ``history_material`` -1).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.wiring import _carry
from neuron_sim.sph.wiring._groups import by_particle

__all__ = ['entry']


def _expand(array, like):
    return array.reshape(array.shape + (1,) * (like.ndim - array.ndim))


def _follow(solver, mass, valid, result, injecting, source_heat):
    """Write the declared per-particle term state after the transfers of ``result``.

    ``mass`` and ``valid`` (E, N) are the particle state before the call, ``injecting`` (E, S) the
    sources that add fluid and ``source_heat`` (E, S) the J/kg their fluid brings to ``enthalpy``.
    Nothing is written when no such field is declared or no particle exchanged mass.
    """
    names = _carry.declared(solver)
    if not names:
        return
    transfer = np.asarray(result['transfer'], np.float64)
    gained = np.maximum(transfer, 0).sum(axis=1)
    lost = -np.minimum(transfer, 0).sum(axis=1)
    touched = (gained > 0) | (lost > 0)
    emptied = np.asarray(valid, bool) & ~np.asarray(result['valid'], bool)
    if not (touched.any() or emptied.any()):
        return
    old = np.asarray(mass, np.float64)
    kept_mass = old - lost
    new = np.asarray(result['mass'], np.float64)
    kept = np.divide(kept_mass, old, out=np.ones_like(old), where=touched & (old > 0))
    diluted = np.divide(kept_mass, new, out=np.ones_like(old), where=touched & (new > 0))
    fresh = np.divide(gained, new, out=np.zeros_like(old), where=touched & (new > 0))
    heat = np.einsum('esn,es->en', np.maximum(transfer, 0), np.where(injecting, source_heat, 0.))
    values = solver.read(*names)
    followed = {}
    for name, value in values.items():
        value = np.asarray(value)
        current = value.astype(np.float64)
        if name in _carry.EXTENSIVE:
            current = _expand(kept, current) * current
            if name == 'enthalpy':
                current = current + heat
        elif name == 'concentration':
            current = _expand(diluted, current) * current
        elif name == 'conformation':
            current = _expand(diluted, current) * current + _expand(fresh, current) * np.eye(3)
        else:
            followed[name] = value
            continue
        followed[name] = np.where(_expand(touched, current), current, value).astype(value.dtype)
    solver.write(**_carry.vacate(followed, emptied))


def entry(sim, source_pos, mass_rate, source_vel, source_temperature, source_specific_heat, source_valid,
          applied_mass, dt, heat_capacity, min_mass, source_latent_heat=0.):
    """Apply every source for one step ``dt`` (E,) to the particles the step left; one call for the batch."""
    solver = sim.solver('sph')
    fields = solver.read('pos', 'vel', 'mass', 'temperature', 'valid', 'support')
    pos = fields['pos']
    shape, dtype = pos.shape[:2], pos.dtype
    radius = np.broadcast_to(fields['support'][:, None], mass_rate.shape)
    arguments = (pos, fields['vel'], fields['mass'], fields['temperature'], by_particle(heat_capacity, shape, dtype),
                 fields['valid'], source_pos, mass_rate, source_vel, source_temperature, source_specific_heat,
                 source_valid, radius, dt)
    floor = by_particle(min_mass, shape, dtype)
    config = solver.options.config
    box = (config.box_size, config.periodic) if solver.options.advance == 'periodic' else None
    result = ops.run('sph_volume_sources', *arguments, min_mass=floor, box=box, device=sim._device)
    result['valid'] = fields['valid'] & (result['mass'] > 0)
    latent = np.broadcast_to(np.asarray(source_latent_heat, np.float64), np.shape(mass_rate))
    if not np.isfinite(latent).all():
        raise ValueError('sph_volume_sources: expected finite source_latent_heat')
    injecting = np.asarray(source_valid, bool) & (np.asarray(mass_rate) > 0)
    specific, thermal = (np.where(injecting, np.asarray(value, np.float64), 0.)
                         for value in (source_specific_heat, source_temperature))
    _follow(solver, fields['mass'], fields['valid'], result, injecting, specific * thermal + latent)
    result['cumulative_applied_mass'] = applied_mass + result['applied_mass']
    return result
