"""Tool glue of ``sph_topology_transfer``.

``sim.tool('sph_topology_transfer', request=..., request_valid=..., request_generation=...)``:
generation-checked split and merge on the current SPH state, followed by a pressure evaluation at
the new particle layout without advancing time. The support radius, skin and neighbor cache are
the SPH state's (``support``, ``skin``, ``cache_*``). ``request_generation`` ``(E, R, 2)`` gives the
versions the requests were made against; stale requests are refused. The new state is written
through ``sim.solver('sph').write`` (``pos``, ``vel``, ``mass``, ``temperature``,
``smoothing_length``, ``material_id``, ``material_params``, ``particle_id``, ``valid``, ``next_id``,
``generation``); the neighbor cache is not written (it is the step's search history: the next
step rebuilds it where particle ids or generations changed). Declared per-particle term state
follows the particles in the same write, as in the ``sph_split_merge`` tool. Returns the
operator's mapping: ``status``, the new ``cache``, ``density``, ``pressure``, ``pair_force``,
``force``, ...

The pressure evaluation pairs particles through the neighbor cache without minimum images, so the
tool raises ``NotImplementedError`` under ``Options(advance='periodic')``.

The operator runs on the Sim's device: on ``"cpu"`` its NumPy reference, on ``"simulator"`` and
``"trainium"`` its kernel. The kernel holds particle ids in int32 and the SPH state numbers them from
2**34 (``state``), so on a device the glue passes every environment's ids (particles, ``next_id``, the
requests and the cache) less the environment's smallest id, and adds it back to the ids the kernel
returns (``particle_id``, ``next_id``, ``pair_id`` and the cache's); -1 stays -1. The operator only
compares ids and counts new ones up from ``next_id``, so the result is the reference's.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.core.sph_neighbor_cache.reference import NeighborCache
from neuron_sim.sph.core.sph_topology_transfer.reference import TopologyCache
from neuron_sim.sph.wiring.sph_split_merge import FIELDS, carried

__all__ = ['entry']

_CACHE = tuple('cache_' + name for name in NeighborCache._fields)


def entry(sim, request, request_valid, request_generation, split_count=2):
    """Apply versioned ``request`` to the SPH state of ``sim``, write it and return the operator's mapping."""
    solver = sim.solver('sph')
    if solver.options.advance == 'periodic':
        raise NotImplementedError("sph_topology_transfer evaluates pressures on neighbor cache pairs without "
                                  "minimum images; it is not available with Options(advance='periodic')")
    state = solver.read(*FIELDS, 'generation', 'support', 'skin', *_CACHE, 'cache_generation')
    cache = TopologyCache(NeighborCache(*(state[name] for name in _CACHE)), state['cache_generation'])
    inputs, request, cache, offset = (state, request, cache, None) if sim._device == 'reference' else \
        _local(state, request, cache)
    result = ops.run(
        'sph_topology_transfer', *(inputs[name] for name in FIELDS), request, request_valid, state['generation'],
        request_generation, state['support'], state['skin'], cache, split_count=split_count, eos='linear',
        device=sim._device)
    if offset is not None:
        result = _global(result, offset)
    terms = carried(solver, state, result, request, split_count)
    solver.write(**{name: result[name] for name in FIELDS}, generation=result['generation'], **terms)
    return result


def _shift(ids, offset):
    """``ids`` (E, ...) less ``offset`` (E,) where they are ids (>= 0); -1 stays -1."""
    ids = np.asarray(ids, np.int64)
    offset = np.asarray(offset, np.int64).reshape(-1, *(1,) * (ids.ndim - 1))
    return np.where(ids >= 0, ids - offset, ids)


def _local(state, request, cache):
    """The ids of ``state``, ``request`` and ``cache`` less each environment's smallest id: ``(state, request,
    cache, offset)``. ValueError when an environment's ids span more than an int32 can hold."""
    request = np.asarray(request)
    columns = [np.asarray(state['particle_id']), np.asarray(state['next_id'])[:, None],
               request.reshape(len(request), -1), np.asarray(cache.neighbors.particle_id)]
    ids = np.concatenate([column.reshape(len(column), -1) for column in columns], axis=1)
    held = ids >= 0
    offset = np.where(held, ids, np.iinfo(np.int64).max).min(axis=1)
    offset = np.where(held.any(axis=1), offset, 0)
    if np.any(np.where(held, ids, offset[:, None]).max(axis=1) - offset >= 2**31 - state['particle_id'].shape[1]):
        raise ValueError('sph_topology_transfer: the particle ids of an environment span more than the int32 ids '
                         'of the kernel can hold')
    local = {**state, 'particle_id': _shift(state['particle_id'], offset), 'next_id': _shift(state['next_id'], offset)}
    neighbors = cache.neighbors._replace(particle_id=_shift(cache.neighbors.particle_id, offset))
    return local, _shift(request, offset), cache._replace(neighbors=neighbors), offset


def _global(result, offset):
    """The kernel's ``result`` with the ids :func:`_local` shifted put back."""
    result = dict(result)
    for name in ('particle_id', 'next_id', 'pair_id'):
        result[name] = _shift(result[name], -offset)
    cache = result['cache']
    result['cache'] = cache._replace(neighbors=cache.neighbors._replace(
        particle_id=_shift(cache.neighbors.particle_id, -offset)))
    return result
