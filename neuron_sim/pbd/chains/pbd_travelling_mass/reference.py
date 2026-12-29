"""Moving point loads on a shared open polyline."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.boundary.pbd_mass_transfer.reference import pbd_mass_transfer
from neuron_sim.pbd.chains.pbd_travelling_mass.static import LoadHistory as LoadHistory


class TravellingMassStep(NamedTuple):
    history: LoadHistory
    withdrawn_momentum: np.ndarray
    added_momentum: np.ndarray
    mass: np.ndarray
    inherited_velocity: np.ndarray
    transfer_impulse: np.ndarray
    projection_impulse: np.ndarray
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


def _locate(points, path, arc, loads):
    lengths = np.hypot.reduce(np.diff(points[:, path], axis=1), axis=-1)
    ends = np.cumsum(lengths, axis=1)
    distance = np.clip(arc, 0, ends[:, -1:])
    segment = (ends[:, None, :] < distance[..., None]).sum(axis=-1)
    at_end = (distance > 0) & (distance == ends[:, -1:])
    segment = np.where(at_end, len(path) - 2, segment)
    rows = np.arange(len(points))[:, None]
    starts = np.zeros_like(ends)
    starts[:, 1:] = ends[:, :-1]
    length = lengths[rows, segment]
    fraction = np.divide(distance - starts[rows, segment], length,
                         out=np.zeros_like(arc), where=length > 0)
    knot = (distance > 0) & (distance == ends[rows, segment])
    fraction = np.where(knot, 1, np.clip(fraction, 0, 1))
    nodes = path[segment[..., None] + np.arange(2)]
    return LoadHistory(nodes, loads[..., None] * np.stack((1 - fraction, fraction), axis=-1))


def pbd_travelling_mass(timestep, position, velocity, acceleration, mass, fixed, valid,
                        path, arc_length, load_mass, load_valid, endpoints, rest_length,
                        constraint_valid, iterations, *, load_velocity=None, history=None) -> TravellingMassStep:
    """Advance particles (E,P,3) with load slots (E,L) and shared distance pairs (C,2).

    Pass back total mass, position, velocity and history together. Old shares
    leave at their current node velocities. Each slot brings its withdrawn
    mean velocity (zero for new slots) or a prescribed (E,L,3) velocity.
    Disabling a slot removes it. A path containing padding disables all loads.

    Arc distances use the pre-prediction geometry. Clamp to physical endpoints;
    an entirely collapsed path selects its first node. Interior knots belong
    to the preceding positive segment. Fixed supports receive the reported
    impulses. Hard distances run in input order with zero initial multipliers.
    """
    dtype = position.dtype
    shape = position.shape[:2]
    path = np.asarray(path)
    if (path.ndim != 1 or path.size < 2 or path.dtype.kind not in 'iu'
            or np.any(path < 0) or np.any(path >= shape[1])):
        raise ValueError('expected a shared in-range path of at least two nodes')
    if (position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape
            or velocity.dtype != dtype or mass.shape != shape or mass.dtype != dtype
            or dtype not in (np.float32, np.float64)):
        raise ValueError('expected matching particle shapes and precision')
    slots = load_mass.shape
    if len(slots) != 2 or slots[0] != shape[0] or arc_length.shape != slots:
        raise ValueError('expected (E,L) load arrays')
    for mask, size in ((valid, shape), (fixed, shape), (load_valid, slots)):
        if mask.shape != size or mask.dtype != np.bool_:
            raise ValueError('expected matching boolean masks')
    active = load_valid & valid[:, path].all(axis=1, keepdims=True)
    if (load_mass.dtype != dtype or arc_length.dtype != dtype or np.any(load_mass[active] < 0)
            or not np.isfinite(load_mass[active]).all() or not np.isfinite(arc_length[active]).all()):
        raise ValueError('expected finite arc and nonnegative finite load in particle precision')
    points = np.where(valid[..., None], position, 0)
    current = _locate(points, path, np.where(active, arc_length, 0), np.where(active, load_mass, 0))
    rows = np.arange(shape[0])[:, None, None]
    base = np.where(valid, mass, 0)
    if not np.all(np.isfinite(base) & (base >= 0)):
        raise ValueError('expected finite nonnegative node mass')
    speed = np.where((valid & ~fixed & (mass > 0))[..., None], velocity, 0)
    withdrawn = np.zeros((*slots, 3), dtype)
    incoming = np.zeros_like(withdrawn)
    if history is not None:
        nodes, shares = history
        if (nodes.shape != (*slots, 2) or shares.shape != nodes.shape or shares.dtype != dtype
                or nodes.dtype.kind not in 'iu' or np.any(nodes < 0) or np.any(nodes >= shape[1])
                or not np.all(np.isfinite(shares) & (shares >= 0))):
            raise ValueError('incompatible load history')
        old = np.zeros_like(base)
        np.add.at(old, (rows, nodes), shares)
        base -= np.where(valid, old, 0)
        if np.any(base < 0):
            raise ValueError('old shares exceed node mass')
        withdrawn = (shares[..., None] * speed[rows, nodes]).sum(axis=2)
        previous = shares.sum(axis=2, keepdims=True)
        np.divide(withdrawn, previous, out=incoming, where=previous > 0)
    if load_velocity is not None:
        if (load_velocity.shape != incoming.shape or load_velocity.dtype != dtype
                or not np.isfinite(load_velocity[active]).all()):
            raise ValueError('expected finite load velocities in particle precision')
        incoming = np.where(active[..., None], load_velocity, 0)

    added = np.zeros_like(base)
    np.add.at(added, (rows, current.nodes), current.shares)
    updated = base + added
    carried = current.shares[..., None] * incoming[:, :, None, :]
    momentum = base[..., None] * speed
    np.add.at(momentum, (rows, current.nodes), carried)
    impulse = np.where(fixed[..., None], momentum, 0)
    mixed = np.where((base > 0)[..., None], speed, 0)
    np.divide(momentum, updated[..., None], out=mixed, where=((added > 0) & ~fixed)[..., None])
    empty = np.empty((shape[0], 0), dtype)
    step = pbd_mass_transfer(timestep, position, mixed, acceleration, updated, fixed, valid,
                             np.empty((0, 2), int), empty, empty.astype(bool), endpoints,
                             rest_length, np.zeros_like(rest_length), constraint_valid, iterations)
    return TravellingMassStep(current, withdrawn, carried.sum(axis=2), updated, mixed, impulse,
                              step.projection_impulse, step.predicted_position, step.position, step.velocity)
