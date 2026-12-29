"""Collapse independent internal nodes of batched open chains."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.scheduling.pbd_dynamic_topology.reference import EdgeHistory, pbd_dynamic_topology
from neuron_sim.pbd.chains.pbd_chain_collapse.static import ChainState as ChainState


class CollapseStep(NamedTuple):
    state: ChainState
    accepted: np.ndarray
    successor: np.ndarray
    transferred_velocity: np.ndarray
    initial_multiplier: np.ndarray
    predicted_position: np.ndarray


def _neighbors(valid):
    slots = np.arange(valid.shape[1])
    left = np.full(valid.shape, -1, dtype=np.intp)
    right = left.copy()
    left[:, 1:] = np.maximum.accumulate(np.where(valid, slots, -1), axis=1)[:, :-1]
    reverse = np.where(valid, slots, len(slots))[:, ::-1]
    right[:, :-1] = np.minimum.accumulate(reverse, axis=1)[:, -2::-1]
    right[right == len(slots)] = -1
    return left, right


def _select(ids, requests, moving, left, right):
    rows, nodes = np.nonzero(moving & (left >= 0) & (right >= 0))
    eligible = np.zeros_like(moving)
    eligible[rows, nodes] = moving[rows, left[rows, nodes]] | moving[rows, right[rows, nodes]]
    accepted = np.zeros(requests.shape, bool)
    removed = np.zeros_like(moving)
    for index, request in enumerate(requests.T):
        rows, nodes = np.nonzero(eligible & (ids == request[:, None]))
        accepted[rows, index] = True
        removed[rows, nodes] = True
        eligible[rows, nodes] = False
        eligible[rows, left[rows, nodes]] = False
        eligible[rows, right[rows, nodes]] = False
    return accepted, removed


def pbd_chain_collapse(timestep, state: ChainState, acceleration, requests, iterations) -> CollapseStep:
    """Collapse then advance one step. Pass the returned state to the next call.

    Each (E, N) row is in chain order, with unique nonnegative IDs and -1
    holes. Vectors are (E, N, 3). Zero mass denotes a stationary anchor.
    Edge data belongs to the outgoing link to the next live slot; last
    nodes and holes have no link. Multipliers belong to this input state.

    Process (E, R) IDs in request order on the original chain. Ignore missing,
    repeated, terminal, fixed, doubly anchored or adjacent-to-accepted nodes.
    Split mass and momentum equally among mobile neighbors. Series lengths
    and compliances add; only unchanged, responsive links carry history.
    """
    ids, position, velocity, mass, rest, compliance, multiplier = state
    if (ids.ndim != 2 or ids.dtype.kind != 'i' or np.any(ids < -1) or requests.ndim != 2
            or requests.shape[0] != len(ids) or requests.dtype.kind != 'i'):
        raise ValueError('expected signed integer node IDs and request rows')
    ordered = np.sort(ids, axis=1)
    if np.any((ordered[:, 1:] >= 0) & (ordered[:, 1:] == ordered[:, :-1])):
        raise ValueError('duplicate node ID')
    vectors = (position, velocity, acceleration)
    scalars = (mass, rest, compliance, multiplier)
    if (any(value.shape != ids.shape + (3,) for value in vectors)
            or any(value.shape != ids.shape for value in scalars)):
        raise ValueError('expected per-slot vectors and scalars')
    if mass.dtype not in (np.float32, np.float64) or any(value.dtype != mass.dtype for value in vectors + scalars):
        raise TypeError('expected common float32 or float64 precision')
    valid = ids >= 0
    left, right = _neighbors(valid)
    linked = valid & (right >= 0)
    for values in (mass[valid], rest[linked], compliance[linked]):
        if not np.all(np.isfinite(values) & (values >= 0)):
            raise ValueError('mass, rest length and compliance must be finite and nonnegative')

    moving = valid & (mass > 0)
    accepted, removed = _select(ids, requests, moving, left, right)
    keep = valid & ~removed
    rows, nodes = np.nonzero(removed)
    before, after = left[rows, nodes], right[rows, nodes]
    new_mass = np.where(keep, mass, 0)
    transferred = np.where((keep & moving)[..., None], velocity, 0)
    momentum = new_mass[..., None] * transferred
    changed = np.zeros_like(keep)
    shares = mass[rows, nodes] / (1 + (moving[rows, before] & moving[rows, after]).astype(mass.dtype))
    for neighbor in (before, after):
        mobile = moving[rows, neighbor]
        target = rows[mobile], neighbor[mobile]
        changed[target] = True
        new_mass[target] += shares[mobile]
        momentum[target] += shares[mobile, None] * velocity[rows[mobile], nodes[mobile]]
    transferred[changed] = momentum[changed] / new_mass[changed, None]

    successor = np.where(keep, right, -1)
    successor[rows, before] = after
    active = successor >= 0
    lengths = np.where(active, rest, 0)
    softness = np.where(active, compliance, 0)
    lengths[rows, before] += rest[rows, nodes]
    softness[rows, before] += compliance[rows, nodes]
    new_ids = np.where(keep, ids, -1)
    slots = np.broadcast_to(np.arange(ids.shape[1]), ids.shape)
    pairs = np.stack((slots, successor), axis=-1)
    responsive = moving | np.take_along_axis(moving, right, axis=1)
    previous = EdgeHistory(np.where(linked & responsive, ids, -1), np.stack((slots, right), axis=-1), multiplier)
    weights = np.divide(1, new_mass, out=np.zeros_like(mass), where=new_mass > 0)
    frame = pbd_dynamic_topology(timestep, position, transferred, acceleration, weights, lengths, softness,
                                 pairs, new_ids, keep, active, iterations, previous)
    batch, edge = np.nonzero(frame.source_slot >= 0)
    target = batch, frame.source_slot[batch, edge]
    initial = np.zeros_like(mass)
    final = np.zeros_like(mass)
    initial[target] = frame.migrated[batch, edge]
    final[target] = frame.history.multiplier[batch, edge]
    updated = ChainState(new_ids, frame.position, frame.velocity, new_mass, lengths, softness, final)
    return CollapseStep(updated, accepted, successor, transferred, initial, frame.predicted_position)
