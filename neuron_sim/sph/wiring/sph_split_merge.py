"""Tool glue of ``sph_split_merge``: ``sim.tool('sph_split_merge', request=..., request_valid=...)``.

Applies one batch of split and merge requests to the current SPH state and writes the new state
through ``sim.solver('sph').write`` (``pos``, ``vel``, ``mass``, ``temperature``,
``smoothing_length``, ``material_id``, ``material_params``, ``particle_id``, ``valid``,
``next_id``, ``generation``). A slot that holds a new particle id after the call starts at
``generation`` 0; every other slot keeps its generation. ``request`` ``(E, R, 2)`` holds particle
ids (``(id, -1)`` splits, two ids merge), ``request_valid`` ``(E, R)``; ``split_count`` is 2 or 8.
Returns the operator's mapping, with ``status`` and ``kinetic_delta`` per request and ``overflow``
and ``neighbors_dirty`` per environment. The next step rebuilds the neighbor search of every
environment whose particles changed. ``sph_topology_transfer`` is the versioned form.

Declared per-particle term state (``concentration`` and its ledgers, ``component_mass``,
``enthalpy``, ``principal``/``rotation``, ``conformation``, ``history_material``) follows the
particles in the same write (``wiring._carry``): amounts such as ``enthalpy`` split in the mass
ratio and add up in a merge, values per unit mass are copied to the children and mass-averaged in a
merge, and a vacated slot holds zero.

With ``Options(advance='periodic')`` a merge takes the minimum image in the box of the SPH
``Config``: the absorbed particle (the higher id) is moved to its image nearest the survivor before
the positions are mass-averaged, so two particles on opposite sides of a periodic face merge at the
face. Positions are then wrapped back into ``[origin, origin + box_size)`` on the periodic axes, as
the periodic step wraps them, and ``crossings`` is written with them: the survivor keeps its own
count, split products start from the parent's, the wraps are added and a vacated slot holds zero.
The returned ``pos`` is the wrapped one.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.boundary.sph_periodic_step.reference import _wrap
from neuron_sim.sph.wiring import _carry

__all__ = ['FIELDS', 'carried', 'entry']

FIELDS = ('pos', 'vel', 'mass', 'temperature', 'smoothing_length', 'material_id', 'material_params', 'particle_id',
          'valid', 'next_id')


def carried(solver, state, result, request, split_count, skip=()):
    """The declared per-particle term fields of ``solver`` (without ``skip``) after a split and merge ``result``.

    ``state`` holds ``FIELDS`` before the call. Returns ``{}`` when no such field is declared.
    """
    names = _carry.declared(solver, skip)
    if not names:
        return {}
    origin, partner, share = _carry.lineage(state['particle_id'], state['valid'], state['next_id'], request,
                                            result['status'], result['particle_id'], result['valid'], split_count)
    return _carry.carry(solver.read(*names), state['mass'], origin, partner, share, material=state['material_id'])


def _box(solver, dtype):
    """``(origin, box_size, periodic)`` of the SPH Config under ``Options(advance='periodic')``, else None."""
    if solver.options.advance != 'periodic':
        return None
    config = solver.options.config
    return np.asarray(config.origin, dtype), np.asarray(config.box_size, dtype), np.asarray(config.periodic, bool)


def _nearest_images(state, request, request_valid, box):
    """``pos`` with the absorbed particle of every merge moved to its image nearest the survivor.

    The merges that ``sph_split_merge`` applies are found as it finds them (ascending id pairs, then
    request slot; unknown, equal, mixed-material or already claimed ids are skipped), so only
    particles that the merge empties are moved.
    """
    _, size, periodic = box
    pos = state['pos'].copy()
    request, request_valid = np.asarray(request), np.asarray(request_valid, bool)
    for env in range(len(pos)):
        slots = {int(state['particle_id'][env, slot]): slot for slot in np.flatnonzero(state['valid'][env])}
        merges = []
        for index in np.flatnonzero(request_valid[env]):
            first, second = (int(value) for value in request[env, index])
            if second != -1:
                merges.append((min(first, second), max(first, second), index))
        claimed = set()
        for first, second, _ in sorted(merges):
            if first == second or first not in slots or second not in slots or first in claimed or second in claimed:
                continue
            left, right = slots[first], slots[second]
            if state['material_id'][env, left] != state['material_id'][env, right]:
                continue
            claimed.update((first, second))
            pos[env, right] -= np.where(periodic, np.round((pos[env, right] - pos[env, left]) / size), 0) * size
    return pos


def _wrapped(state, result, request, split_count, box):
    """``result['pos']`` wrapped into the box and the ``crossings`` of the new slots.

    A slot starts from the count of the old slot its particle descends from (the survivor's own for a
    merge, the parent's for a split product, zero when vacant); the wraps are added to it.
    """
    crossings = state['crossings'].astype(np.int64)
    origin, _, _ = _carry.lineage(state['particle_id'], state['valid'], state['next_id'], request,
                                  result['status'], result['particle_id'], result['valid'], split_count)
    env = np.arange(len(origin))[:, None]
    counts = np.where((origin >= 0)[..., None], crossings[env, np.maximum(origin, 0)], 0)
    pos = _wrap(result['pos'], result['valid'], *box, counts)
    return pos, counts.astype(state['crossings'].dtype)


def entry(sim, request, request_valid, split_count=2):
    """Apply ``request`` to the SPH state of ``sim``, write it and return the mapping of ``sph_split_merge``."""
    solver = sim.solver('sph')
    state = solver.read(*FIELDS, 'generation')
    box = _box(solver, state['pos'].dtype)
    inputs = dict(state)
    if box is not None:
        state['crossings'] = solver.read('crossings')['crossings']
        inputs['pos'] = _nearest_images(state, request, request_valid, box)
    result = ops.run('sph_split_merge', *(inputs[name] for name in FIELDS), request, request_valid,
                     split_count=split_count, device=sim._device)
    written = {}
    if box is not None:
        result['pos'], written['crossings'] = _wrapped(state, result, request, split_count, box)
    fresh = result['valid'] & (result['particle_id'] != state['particle_id'])
    generation = np.where(fresh, 0, state['generation'])
    terms = carried(solver, state, result, request, split_count)
    solver.write(**{name: result[name] for name in FIELDS}, generation=generation, **written, **terms)
    return result
