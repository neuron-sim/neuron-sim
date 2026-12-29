"""Atomic, fixed-capacity chain refinement and one warm-started XPBD step."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.scheduling.pbd_dynamic_topology.reference import EdgeHistory, _migrate, pbd_dynamic_topology
from neuron_sim.pbd.scheduling.pbd_edge_refine.static import Chain as Chain
from neuron_sim.pbd.scheduling.pbd_edge_refine.static import Refinement as Refinement


class RefineStep(NamedTuple):
    committed: np.ndarray
    node_slot: np.ndarray
    right_slot: np.ndarray
    refined: Chain
    migrated: np.ndarray
    predicted_position: np.ndarray
    state: Chain
    history: EdgeHistory


def _duplicates(keys):
    ordered = np.sort(keys, axis=1)
    return ((ordered[:, 1:] >= 0) & (ordered[:, 1:] == ordered[:, :-1])).any(axis=1)


def _allocate(occupied, selected):
    slots = np.full(selected.shape, -1, dtype=np.intp)
    rows, free = np.nonzero(~occupied)
    rank = (~occupied).cumsum(axis=1)[rows, free]
    slots[selected] = free[rank <= selected.sum(axis=1)[rows]]
    return slots


def _validate(chain, requests):
    nodes = chain.valid.shape
    edges = chain.constraint_valid.shape
    edits = requests.enabled.shape
    if (any(len(shape) != 2 or shape[0] != len(chain.position) for shape in (nodes, edges, edits))
            or any(mask.dtype != np.bool_ for mask in (chain.valid, chain.constraint_valid, requests.enabled))):
        raise ValueError('expected batched node, edge and request masks')
    dtype = chain.position.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64')
    for array, shape in ((chain.position, nodes + (3,)), (chain.velocity, nodes + (3,)),
                         (chain.acceleration, nodes + (3,)), (chain.inv_mass, nodes),
                         (chain.rest_length, edges), (chain.compliance, edges),
                         (requests.ratio, edits), (requests.mass_share, edits + (2,))):
        if array.shape != shape or array.dtype != dtype:
            raise ValueError('incompatible floating array shape or precision')
    for array, shape in ((chain.endpoints, edges + (2,)), (chain.edge_id, edges),
                         (requests.parent_slot, edits), (requests.child_id, edits + (2,))):
        if array.shape != shape or array.dtype.kind != 'i':
            raise ValueError('expected signed integer slots and IDs')
    rows, slots = np.nonzero(chain.constraint_valid)
    pairs = chain.endpoints[rows, slots]
    if (np.any(pairs < 0) or np.any(pairs >= nodes[1]) or np.any(pairs[:, 0] == pairs[:, 1])
            or not chain.valid[rows[:, None], pairs].all()):
        raise ValueError('live edges require two distinct live nodes')
    for values in (chain.inv_mass[chain.valid], chain.rest_length[rows, slots], chain.compliance[rows, slots]):
        if not np.all(np.isfinite(values) & (values >= 0)):
            raise ValueError('invalid live mass or edge parameters')


def pbd_edge_refine(timestep, chain, requests, previous=None) -> RefineStep:
    """Split (E,R) enabled parent slots, then perform one sweep in edge slot order.

    The left child replaces the parent. Assign free nodes and right edges in
    ascending slot order to successive requests. Child IDs (E,R,2) must be
    fresh. Each mass share (E,R,2) is a fraction of the original endpoint
    mass; fixed nodes donate zero. Interpolate position and acceleration at
    ratio from left to right. Previous EdgeHistory uses the same capacity
    and timestep, but may be permuted. Outputs use physical slots. Rejected
    rows preserve the input chain and previous history without advancing.
    """
    _validate(chain, requests)
    parent, ratio, share, children, enabled = requests
    live = chain.constraint_valid
    ids = np.where(live, chain.edge_id, -1).astype(np.int64)
    if np.any(ids[live] < 0) or _duplicates(ids).any():
        raise ValueError('expected unique nonnegative live edge IDs')
    if previous is None:
        previous = EdgeHistory(ids.copy(), np.where(live[..., None], chain.endpoints, -1),
                               np.zeros_like(chain.compliance))
    if previous.edge_id.shape != live.shape:
        raise ValueError('history capacity must match edge capacity')
    migrated = _migrate(previous, ids, chain.endpoints, chain.position.dtype)
    new_ids = np.where(enabled[..., None], children, -1).reshape(len(ids), 2 * enabled.shape[1])
    count = enabled.sum(axis=1)
    reject = (count > (~chain.valid).sum(axis=1)) | (count > (~live).sum(axis=1))
    reject |= _duplicates(np.where(enabled, parent, -1)) | _duplicates(np.concatenate((ids, new_ids), axis=1))
    legal = ((parent >= 0) & (parent < live.shape[1]) & (ratio > 0) & (ratio < 1)
             & (children >= 0).all(axis=2) & ((share >= 0) & (share < 1)).all(axis=2))
    reject |= (enabled & ~legal).any(axis=1)
    rows, edits = np.nonzero(enabled & ~reject[:, None])
    reject[rows[~live[rows, parent[rows, edits]]]] = True
    rows, edits = np.nonzero(enabled & ~reject[:, None])
    pairs = chain.endpoints[rows, parent[rows, edits]]
    weights = chain.inv_mass[rows[:, None], pairs]
    fractions = share[rows, edits]
    reject[rows[((weights == 0) & (fractions != 0)).any(axis=1) | (fractions.sum(axis=1) == 0)]] = True
    spent = np.zeros_like(chain.inv_mass)
    np.add.at(spent, (rows[:, None], pairs), fractions)
    reject |= (spent >= 1).any(axis=1)
    selected = enabled & ~reject[:, None]
    node_slot = _allocate(chain.valid, selected)
    right_slot = _allocate(live, selected)
    rows, edits = np.nonzero(selected)
    left = parent[rows, edits]
    right = right_slot[rows, edits]
    node = node_slot[rows, edits]
    start, end = chain.endpoints[rows, left].T
    portion = ratio[rows, edits]
    refined = Chain(*(array.copy() for array in chain))._replace(
        endpoints=chain.endpoints.astype(np.intp), edge_id=chain.edge_id.astype(np.int64))
    refined.valid[rows, node] = True
    refined.constraint_valid[rows, right] = True
    refined.endpoints[rows, left, 1] = node
    refined.endpoints[rows, right, 0] = node
    refined.endpoints[rows, right, 1] = end
    refined.edge_id[rows, left], refined.edge_id[rows, right] = children[rows, edits].T
    for values in (refined.rest_length, refined.compliance):
        values[rows, right] = values[rows, left] * (1 - portion)
        values[rows, left] *= portion
    for values in (refined.position, refined.acceleration):
        values[rows, node] = (1 - portion[:, None]) * values[rows, start] + portion[:, None] * values[rows, end]
    donors = (spent > 0) & ~reject[:, None]
    refined.inv_mass[donors] /= 1 - spent[donors]
    pairs = chain.endpoints[rows, left]
    weights = chain.inv_mass[rows[:, None], pairs]
    donated = np.divide(share[rows, edits], weights, out=np.zeros_like(weights), where=weights > 0)
    mass = donated.sum(axis=1)
    refined.inv_mass[rows, node] = 1 / mass
    momentum = donated[..., None] * chain.velocity[rows[:, None], pairs]
    refined.velocity[rows, node] = momentum.sum(axis=1) / mass[:, None]
    migrated[rows, right] = migrated[rows, left]

    active = refined.constraint_valid & ~reject[:, None]
    warm = EdgeHistory(np.where(active, refined.edge_id, -1), refined.endpoints, migrated)
    step = pbd_dynamic_topology(timestep, refined.position, refined.velocity, refined.acceleration,
                                refined.inv_mass, refined.rest_length, refined.compliance, refined.endpoints,
                                refined.edge_id, refined.valid & ~reject[:, None], active, 1, warm)
    batch, compact = np.nonzero(step.source_slot >= 0)
    multiplier = np.zeros_like(migrated)
    multiplier[batch, step.source_slot[batch, compact]] = step.history.multiplier[batch, compact]
    history = EdgeHistory(warm.edge_id, np.where(active[..., None], refined.endpoints, -1), multiplier)
    for target, old in zip(history, previous, strict=True):
        target[reject] = old[reject]
    step.predicted_position[reject] = chain.position[reject]
    step.position[reject] = chain.position[reject]
    step.velocity[reject] = chain.velocity[reject]
    state = refined._replace(position=step.position, velocity=step.velocity)
    return RefineStep(~reject, node_slot, right_slot, refined, migrated, step.predicted_position, state, history)
