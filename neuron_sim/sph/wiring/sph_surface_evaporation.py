"""Evaporation at the SPH free surface after every step: the ``after`` row of ``sph_surface_evaporation``.

Constants: ``specific_heat`` (J/kg/K) and ``latent_heat`` (J/kg), each a scalar or ``(E, N)``;
``ambient_temperature`` (K), ``relative_humidity`` (fraction) and ``evaporation_coefficient``
(kg/m²/s/K), each a scalar or ``(E,)``. The row writes ``mass``, ``temperature`` and ``valid``: a
particle that evaporates completely is no longer valid.

The declared ``enthalpy`` (total J per particle, as ``sph_enthalpy_phase`` reads it) follows in the
same call, the way the operator treats the temperature: the whole particle first gives up the
latent heat of the vapour (``latent_out``), then the vapour leaves with its share of what is left,
``H_new = (H - latent_out) * m_new / m``. With ``H = m c T`` this removes ``latent_out +
sensible_out`` and the temperature recovered from the enthalpy drops as the written temperature
does. The other declared term state stays as it is: ``concentration`` per unit mass and the
amounts ``component_mass``, ``cumulative_heat`` and ``cumulative_exchange``. In the slot of a
particle that evaporates completely, the glue sets the declared per-particle term state to its
vacant value (zero, ``history_material`` -1; ``wiring._carry``).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.wiring import _carry, sph_surface_exchange
from neuron_sim.sph.wiring._frame import frame
from neuron_sim.sph.wiring._groups import by_particle

__all__ = ['entry']


def _follow(solver, mass, valid, result):
    """Write the declared per-particle term state after evaporation (``enthalpy`` and vacated slots).

    ``mass`` and ``valid`` (E, N) are the particle state before the call. Nothing is written when no
    such field is declared, or when no slot is emptied and no declared enthalpy changes.
    """
    names = _carry.declared(solver)
    emptied = np.asarray(valid, bool) & ~np.asarray(result['valid'], bool)
    lost = np.asarray(valid, bool) & (np.asarray(result['evaporated_mass']) > 0)
    if not names or not (emptied.any() or (lost.any() and 'enthalpy' in names)):
        return
    values = solver.read(*names)
    if 'enthalpy' in values and lost.any():
        enthalpy = values['enthalpy']
        old = np.asarray(mass, np.float64)
        kept = np.divide(np.asarray(result['mass'], np.float64), old, out=np.ones_like(old), where=lost & (old > 0))
        cooled = (enthalpy.astype(np.float64) - np.asarray(result['latent_out'], np.float64)) * kept
        values['enthalpy'] = np.where(lost, cooled, enthalpy).astype(enthalpy.dtype)
    solver.write(**_carry.vacate(values, emptied))


def entry(sim, dt, specific_heat, latent_heat, ambient_temperature, relative_humidity, evaporation_coefficient):
    """Evaporate for one step ``dt`` (E,) on the frame the step left.

    The exposed area of each particle is the ``area`` of ``sph_surface_exchange`` on the same frame,
    with the particle's total heat capacity ``mass * specific_heat`` and no convection or radiation.
    A valid particle the step leaves out (a non-finite position, velocity or mass, or a mass that is not
    positive) does not evaporate: it keeps its ``mass``, ``temperature`` and ``valid``.
    """
    fields = frame(sim)
    pos = fields['pos']
    capacity = fields['mass'] * by_particle(specific_heat, pos.shape[:2], pos.dtype)
    area = sph_surface_exchange.evaluate(sim, fields, fields['temperature'], capacity, ambient_temperature, 0, 0,
                                         dt)['area']
    use = fields['active'] & np.isfinite(fields['vel']).all(axis=-1)
    result = ops.run(
        'sph_surface_evaporation', fields['vel'], fields['mass'], fields['temperature'], use, area, specific_heat,
        latent_heat, ambient_temperature, relative_humidity, evaporation_coefficient, dt, device=sim._device)
    left = fields['valid'] & ~use
    if left.any():
        for name in ('mass', 'temperature'):
            result[name] = np.where(left, fields[name], result[name]).astype(np.asarray(result[name]).dtype)
        result['valid'] = np.asarray(result['valid'], bool) | left
    _follow(sim.solver('sph'), fields['mass'], fields['valid'], result)
    return result
