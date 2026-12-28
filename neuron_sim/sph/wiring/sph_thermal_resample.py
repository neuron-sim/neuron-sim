"""Tool glue of ``sph_thermal_resample``.

``sim.tool('sph_thermal_resample', request=..., request_valid=..., heat_capacity=...)`` runs
``sph_split_merge`` on the current SPH state plus the conservative transfer of heat capacity and
species to the products. The neighbors of the reconstruction are the cell pairs of the current
frame (``wiring._frame.frame``: the pairs the next step starts from). ``heat_capacity`` is the
total heat capacity per particle, scalar or ``(E, N)``. ``concentration`` ``(E, N, C)`` is taken
from the argument, else from the SPH state when it declares one, else one zero channel.

The new state is written as by the ``sph_split_merge`` tool (``generation`` 0 for slots with a
new particle id); a concentration read from the state is written back to it. The other declared
per-particle term state (the ledgers ``cumulative_heat`` and ``cumulative_exchange``,
``component_mass``, ``enthalpy``, ``principal``/``rotation``, ``conformation``,
``history_material``, and ``concentration`` when it is given as an argument) follows the
particles in the same write, as in the ``sph_split_merge`` tool. Returns the operator's mapping,
including the new ``heat_capacity`` and ``concentration``.

When ``enthalpy`` is declared, the products of a split are rebuilt from the parent's neighbors in
enthalpy as well: the operator runs a second time on the enthalpy per unit mass with the mass as
the capacity, and each product takes the parent's share plus its mass times the rebuilt change of
enthalpy per unit mass. The products' changes cancel, so the parent's enthalpy is conserved, and a
temperature derived from the enthalpy follows the gradient as ``temperature`` does instead of
staying the parent's. Kept and merged particles carry their enthalpy as in ``sph_split_merge``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.wiring import _carry
from neuron_sim.sph.wiring._frame import frame
from neuron_sim.sph.wiring.sph_split_merge import FIELDS, carried

__all__ = ['entry']


def _enthalpy(solver, state, result, request, request_valid, current, split_count, carried_enthalpy, device):
    """``carried_enthalpy`` with each split product's enthalpy rebuilt from the parent's neighbors.

    The operator runs on the enthalpy per unit mass (``temperature``) with the mass as the heat
    capacity; a product's enthalpy is its carried share plus its new capacity times the change of
    its rebuilt value from the parent's.
    """
    enthalpy = solver.read('enthalpy')['enthalpy']
    mass, valid = state['mass'], state['valid']
    specific = np.divide(enthalpy, mass, out=np.zeros_like(mass), where=valid & (mass > 0))
    inputs = {**state, 'temperature': specific}
    rebuilt = ops.run(
        'sph_thermal_resample', *(inputs[name] for name in FIELDS), request, request_valid, np.where(valid, mass, 1),
        np.zeros((*mass.shape, 1), mass.dtype), current['pair'], current['pair_valid'], split_count=split_count,
        device=device)
    origin, _, share = _carry.lineage(state['particle_id'], valid, state['next_id'], request, result['status'],
                                      result['particle_id'], result['valid'], split_count)
    product = result['valid'] & (origin >= 0) & (share < 1)
    parent = specific[np.arange(len(mass))[:, None], np.maximum(origin, 0)]
    change = rebuilt['heat_capacity'] * (rebuilt['temperature'] - parent)
    return np.where(product, carried_enthalpy + change, carried_enthalpy).astype(carried_enthalpy.dtype)


def entry(sim, request, request_valid, heat_capacity, concentration=None, split_count=2):
    """Apply ``request`` with heat and species transfer, write the state and return the operator's mapping."""
    solver = sim.solver('sph')
    state = solver.read(*FIELDS, 'generation')
    current = frame(sim)
    pos = state['pos']
    nenv, nparticle = pos.shape[:2]
    declared = concentration is None and 'concentration' in solver.fields
    if declared:
        concentration = solver.read('concentration')['concentration']
    species = (np.zeros((nenv, nparticle, 1), pos.dtype) if concentration is None
               else np.asarray(concentration, pos.dtype))
    shape = species.shape
    if species.ndim == 2:
        species = species[..., None]
    capacity = np.broadcast_to(np.asarray(heat_capacity, pos.dtype), (nenv, nparticle))
    result = ops.run(
        'sph_thermal_resample', *(state[name] for name in FIELDS), request, request_valid, capacity, species,
        current['pair'], current['pair_valid'], split_count=split_count, device=sim._device)
    fresh = result['valid'] & (result['particle_id'] != state['particle_id'])
    terms = carried(solver, state, result, request, split_count, skip=('concentration',) if declared else ())
    if declared:
        terms['concentration'] = result['concentration'].reshape(shape).astype(pos.dtype)
    if 'enthalpy' in terms:
        terms['enthalpy'] = _enthalpy(solver, state, result, request, request_valid, current, split_count,
                                      terms['enthalpy'], sim._device)
    solver.write(**{name: result[name] for name in FIELDS}, generation=np.where(fresh, 0, state['generation']),
                 **terms)
    return result
