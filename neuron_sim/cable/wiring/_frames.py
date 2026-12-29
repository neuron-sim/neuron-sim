"""Shared pieces of the cable rotational terms: material directors and spins (``cable_material``,
``cable_spin``), cable sections (``cable_section_quat``, ``cable_section_omega``) and their initial values.

A per-segment value is stored on the lower live slot of its segment, like the segment fields of the cable
snapshot; the terms run on the live chains of the committed snapshot and keep their state on the slots of
the bound frame."""

import numpy as np

from neuron_sim import ops
from neuron_sim.cable.wiring import _thermal

timestep = _thermal.timestep


def directors(target, groups, dtype, device='reference'):
    """Initial ``cable_material``: the transported directors of ``cable_frame_transport`` on the pose of
    ``target`` (live chains ``groups``) with zero spin, seeded per chain with the world axis least aligned with
    its first segment. ``device`` is where the operator runs: the attach makes the initial field on the host
    (the default); a query that needs the directors of the committed pose passes the Sim's device, where it
    runs the operator's kernel."""
    out = np.zeros(np.shape(target['position']), dtype)
    for group in groups:
        if not len(group.edges):
            continue
        position = group.nodes(np.asarray(target['position'], dtype))
        first = np.abs(position[:, 1] - position[:, 0])
        seed = np.eye(3, dtype=dtype)[np.argmin(first, axis=-1)][:, None]
        frames = ops.run('cable_frame_transport', position, group.edges, seed, device=device)
        group.place(out, frames.director, segment=True)
    return out


def sections(target, groups, dtype):
    """Initial ``cable_section_quat``: per segment of the live chains ``groups`` of ``target``, the wxyz
    rotation of least angle that turns the local z axis onto the segment direction; identity on the other
    slots."""
    out = np.zeros((*np.shape(target['position'])[:-1], 4), dtype)
    out[..., 0] = 1
    unit = ops.reference('vector_math', 'normalize_with_norm')
    turn = ops.reference('vector_math', 'axis_angle_to_quat')
    for group in groups:
        if not len(group.edges):
            continue
        position = group.nodes(np.asarray(target['position'], dtype))
        tangent, _ = unit(position[:, 1:] - position[:, :-1])
        axis, sine = unit(np.cross(np.array([0, 0, 1], dtype), tangent))
        group.place(out, turn(axis, np.arctan2(sine, tangent[..., 2])), segment=True)
    return out


def node_rows(values):
    """Per-segment rows ``(chain, edge, ...)`` as per-node rows ``(chain, node, ...)``: every node takes the
    value of the segment that leaves it, the last node that of the segment that enters it."""
    return np.concatenate((values, values[:, -1:]), axis=1)


def node_mean(values):
    """Per-segment rows ``(chain, edge, ...)`` as the mean over the segments that meet at each node."""
    total = np.zeros((values.shape[0], values.shape[1] + 1, *values.shape[2:]), values.dtype)
    count = np.zeros(total.shape[:2] + (1,) * (values.ndim - 2), values.dtype)
    total[:, :-1] += values
    total[:, 1:] += values
    count[:, :-1] += 1
    count[:, 1:] += 1
    return total / count


def dual_length(length):
    """Per-segment reference lengths ``(chain, edge)`` as node lengths: half of every segment that meets
    the node."""
    out = np.zeros((length.shape[0], length.shape[1] + 1), length.dtype)
    out[:, :-1] += length / 2
    out[:, 1:] += length / 2
    return out


def frames(group, snapshot, material, device):
    """``cable_twist`` at zero coefficients and timestep on one group: tangent, director, binormal and
    ``frame_valid`` of every segment for the stored directors ``material`` (the group's rows)."""
    return ops.run('cable_twist', group.nodes(snapshot['position']), group.edges, material, 0, 0, 0, 0, 0,
                   device=device)


def advance(sim, call, state, segment=(), updates=None, nodes=(), segments=()):
    """Run ``call(group, snapshot, rows)`` on every live chain with an edge of the committed snapshot.

    ``state`` holds bound-frame grids by name; ``rows`` holds their rows of the chain, node rows or, for the
    names in ``segment``, segment rows. ``call`` returns a mapping or a named tuple. ``updates`` maps an
    output to the ``state`` name it replaces (rows of the same kind); the reported ``nodes`` and ``segments``
    outputs are placed on the committed grid. State values move between the two grids by node identity; a
    slot the other grid does not hold keeps its own value. Returns the new state grids (bound frame) with the
    reported outputs, and the snapshot.
    """
    updates = dict(updates or {})
    solver = sim.solver('cable')
    bound = solver.bound_ids()
    snapshot = solver.committed()
    ids = snapshot['node_id']
    current = {name: solver.remap(value, bound, ids, np.array(value, copy=True)) for name, value in state.items()}
    new = {name: np.array(value, copy=True) for name, value in current.items()}
    out = {}
    grid = ids.shape
    for group in solver.chains(snapshot):
        if not len(group.edges):
            continue
        rows = {name: group.segments(value) if name in segment else group.nodes(value)
                for name, value in current.items()}
        result = call(group, snapshot, rows)
        result = result._asdict() if hasattr(result, '_asdict') else dict(result)
        for output, name in updates.items():
            group.place(new[name], result[output], segment=name in segment)
        for name in (*nodes, *segments):
            value = np.asarray(result[name])
            group.place(out.setdefault(name, np.zeros(grid + value.shape[2:], value.dtype)), value,
                        segment=name in segments)
    for name in updates.values():
        out[name] = solver.remap(new[name], ids, bound, np.array(state[name], copy=True))
    return out, snapshot
