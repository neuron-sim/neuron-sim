"""Resident solver index contract and inspection of already labelled island snapshots."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout
from neuron_sim.runtime.layout_constraint import make_constraint_layout

OPERATOR = Operator(
    name="solver_island_binding",
    summary="Resident solver index contract and inspection of already labelled island snapshots.",
    reference=(),
    kernel=(),
    static=(),
    host=("Axis", "IslandLayout", "build", "Indices", "Binding", "describe", "validate"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True)
class Axis:
    capacity: int
    owner: str
    start: str
    count: str
    to_global: str
    to_packed: str
    outputs: tuple[str, ...]


@dataclass(frozen=True)
class IslandLayout:
    """Static identity is the global slot, not the (possibly repeated) type/id pair."""

    ntree: int
    efc_type: tuple[int, ...]
    efc_id: tuple[int, ...]
    dof_treeid: tuple[int, ...]
    rows: Axis
    dofs: Axis


def build(model):
    """Describe device index buffers without accessing any frame or solver state."""
    constraints = make_constraint_layout(model)
    rows = Axis(constraints.nefc_max, 'efc_island', 'island_iefcadr', 'island_nefc',
                'map_iefc2efc', 'map_efc2iefc', ('efc_force',))
    dofs = Axis(model.nv, 'dof_island', 'island_idofadr', 'island_nv',
                'map_idof2dof', 'map_dof2idof', ('qacc', 'qfrc_constraint'))
    fields = layout.table(model)
    for axis in (rows, dofs):
        for name in axis.outputs:
            if layout.field_shapes(fields[name], model)[0] != (axis.capacity,):
                raise ValueError(f'incompatible solver output: {name}')
    return IslandLayout(model.ntree, tuple(map(int, constraints.efc_type)), tuple(map(int, constraints.efc_id)),
                        tuple(map(int, model.dof_treeid)), rows, dofs)


@dataclass(frozen=True)
class Indices:
    """Per environment: to_global[start[island] + local] addresses one global output slot.

    start/count have ntree slots; other arrays have the global axis capacity.
    Unused indices are -1. Local numbering follows ascending global slot order.
    Free dofs follow the island spans in both maps but have no owner or local index.
    """

    owner: np.ndarray
    start: np.ndarray
    count: np.ndarray
    to_global: np.ndarray
    to_packed: np.ndarray
    local: np.ndarray


@dataclass(frozen=True)
class Binding:
    layout: IslandLayout
    valid: np.ndarray
    nisland: np.ndarray
    rows: Indices
    dofs: Indices
    free_dof: np.ndarray


def _array(name, values, shape, kinds='i'):
    values = np.asarray(values)
    if values.shape != shape or values.dtype.kind not in kinds:
        raise ValueError(f'invalid {name} shape or dtype')
    return values


def _pack(owner, present, name, free=None):
    count = np.zeros(present.shape, np.int32)
    local = np.full(owner.shape, -1, np.int32)
    for island in range(present.shape[1]):
        member = owner == island
        count[:, island] = member.sum(axis=1)
        rank = member.cumsum(axis=1, dtype=np.int32) - 1
        np.copyto(local, rank, where=member)
    if not np.array_equal(count > 0, present):
        raise ValueError(f'island without {name}')
    start = np.where(present, count.cumsum(axis=1, dtype=np.int32) - count, -1)
    to_packed = np.full_like(local, -1)
    to_global = np.full_like(local, -1)
    env, slot = np.nonzero(owner >= 0)
    packed = start[env, owner[env, slot]] + local[env, slot]
    to_packed[env, slot] = packed
    to_global[env, packed] = slot
    if free is not None:
        env, slot = np.nonzero(free)
        tail = count.sum(axis=1, keepdims=True) + free.cumsum(axis=1) - 1
        packed = tail[env, slot]
        to_packed[env, slot] = packed
        to_global[env, packed] = slot
    return Indices(owner, start, count, to_global, to_packed, local)


def describe(spec, islands, efc_active, valid=None):
    """Materialize a snapshot from newton_islands.Islands labels, never infer connectivity.

    This is for inspecting supplied indices, not a host step in the device plan.
    Free dofs retain their global slots (qacc_smooth, zero constraint force).
    """
    if np.ndim(islands.nisland) != 1:
        raise ValueError('invalid nisland shape')
    nenv = len(islands.nisland)
    if valid is None:
        valid = np.ones(nenv, bool)
    valid = _array('valid', valid, (nenv,), 'b').copy()
    nisland = np.where(valid, _array('nisland', islands.nisland, (nenv,)), 0)
    if np.any((nisland < 0) | (nisland > spec.ntree)):
        raise ValueError('invalid nisland')
    nisland = nisland.astype(np.int32)
    present = np.arange(spec.ntree) < nisland[:, None]

    def labels(name, width):
        values = _array(name, getattr(islands, name), (nenv, width))
        values = np.where(valid[:, None], values, -1)
        if np.any((values < -1) | (values >= nisland[:, None])):
            raise ValueError(f'invalid {name} label')
        return values.astype(np.int32)

    tree = labels('tree_island', spec.ntree)
    dof = labels(spec.dofs.owner, spec.dofs.capacity)
    row = labels(spec.rows.owner, spec.rows.capacity)
    if not np.array_equal(dof, tree[:, spec.dof_treeid]):
        raise ValueError('dof_island disagrees with tree_island')
    active = _array('efc_active', efc_active, row.shape, 'b')
    if not np.array_equal(row >= 0, active & valid[:, None]):
        raise ValueError('efc_island disagrees with efc_active')
    free = valid[:, None] & (dof == -1)
    return Binding(spec, valid, nisland, _pack(row, present, 'rows'), _pack(dof, present, 'dofs', free), free)


def validate(binding, spec, islands, efc_active, valid=None):
    """Check both directions against the current frame, including padding and unused slots."""
    if binding.layout != spec:
        raise ValueError('wrong island layout')
    expected = describe(spec, islands, efc_active, valid)
    def check(name, actual, reference):
        if np.asarray(actual).dtype != reference.dtype or not np.array_equal(actual, reference):
            raise ValueError(f'invalid {name}')

    for name in ('valid', 'nisland', 'free_dof'):
        check(name, getattr(binding, name), getattr(expected, name))
    for axis in ('rows', 'dofs'):
        actual = getattr(binding, axis)
        for name, values in vars(getattr(expected, axis)).items():
            check(f'{axis}.{name}', getattr(actual, name), values)
