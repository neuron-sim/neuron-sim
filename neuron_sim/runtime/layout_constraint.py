# Copyright 2023 DeepMind Technologies Limited
# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
"""Static row layout adapted from MJX constraint.py; limit sides from MuJoCo 4.1.0 engine_core_constraint.c."""

from dataclasses import dataclass
from functools import partial
from operator import index
from types import MappingProxyType

import numpy as np

from neuron_sim.runtime import layout_contact
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.types import ConeType, DisableBit, EqType, JointType
from neuron_sim.types import ConstraintType as CT

FLAG_BITS = {'SOLVER_NOT_CONVERGED': 16, 'SOLVER_NOT_SPD': 17}
# Usable SBUF bytes of one partition: runtime.conv.CAPACITY, which this host-only module cannot import.
PARTITION_BYTES = 212984
COUNTERS = ['solver_not_converged']


@dataclass(frozen=True)
class Family:
    name: str
    rows: slice


@dataclass(frozen=True)
class ConstraintLayout:
    families: tuple[Family, ...]
    efc_type: np.ndarray
    efc_id: np.ndarray
    contact_efc_address: np.ndarray
    starts: MappingProxyType
    ne: int
    nf: int
    nl: int
    nc: int

    @property
    def nefc_max(self):
        return len(self.efc_type)


def _readonly(values):
    return np.frombuffer(np.asarray(values, dtype=np.int32).tobytes(), dtype=np.int32)


def check_supported(m):
    if m.nflex:
        raise NotImplementedError('flex constraints')
    for kind in np.unique(m.eq_type):
        if kind not in (EqType.CONNECT, EqType.WELD, EqType.JOINT, EqType.TENDON):
            raise NotImplementedError(f'equality {EqType(kind).name}')


class _Rows:
    """Row families as they are appended: equality, friction loss, limits, then contacts."""

    def __init__(self, m):
        self.disabled = m.opt.disableflags
        self.groups, self.types, self.ids, self.starts = [], [], [], {}

    def add(self, bit, kind, objects, widths, name=None):
        if self.disabled & (DisableBit.CONSTRAINT | bit):
            return
        first = len(self.ids)
        for obj, width in zip(objects, widths, strict=True):
            self.starts[kind, obj] = len(self.ids)
            self.ids.extend([obj] * width)
        if len(self.ids) > first:
            self.types.extend([kind] * (len(self.ids) - first))
            self.groups.append(Family(name or kind.name.lower(), slice(first, len(self.ids))))


def _noncontact(m):
    """The equality, friction-loss and limit rows, and the counts ne, nf and nl."""
    rows = _Rows(m)
    for eq, width in ((EqType.CONNECT, 3), (EqType.WELD, 6), (EqType.JOINT, 1), (EqType.TENDON, 1)):
        objects = np.flatnonzero(m.eq_type == eq)
        rows.add(DisableBit.EQUALITY, CT.EQUALITY, objects, [width] * len(objects), 'equality_' + eq.name.lower())
    ne = len(rows.ids)
    for kind, losses in ((CT.FRICTION_DOF, m.dof_frictionloss), (CT.FRICTION_TENDON, m.tendon_frictionloss)):
        objects = np.flatnonzero(losses > 0)
        rows.add(DisableBit.FRICTIONLOSS, kind, objects, [1] * len(objects))
    nf = len(rows.ids) - ne
    joints = np.flatnonzero(m.jnt_limited)
    rows.add(DisableBit.LIMIT, CT.LIMIT_JOINT, joints, np.where(m.jnt_type[joints] == JointType.BALL, 1, 2))
    tendons = np.flatnonzero(m.tendon_limited)
    rows.add(DisableBit.LIMIT, CT.LIMIT_TENDON, tendons, [2] * len(tendons))
    return rows, ne, nf, len(rows.ids) - ne - nf


def contact_row_widths(m, dims):
    """Constraint rows of contact slots of condim ``dims`` under the model's friction cone.

    A frictionless slot (condim 1) has one row; a pyramidal slot of condim d has 2 (d - 1) rows, an elliptic
    one d rows.
    """
    dims = np.asarray(dims)
    pyramidal = m.opt.cone == ConeType.PYRAMIDAL
    return np.where(dims == 1, 1, 2 * (dims - 1) if pyramidal else dims)


def _build(m):
    check_supported(m)
    rows, ne, nf, nl = _noncontact(m)
    dims = layout_contact.make_contact_layout(m).contact_dim
    addresses = np.full(len(dims), -1, dtype=np.int32)
    pyramidal = m.opt.cone == ConeType.PYRAMIDAL
    for kind, slots in ((CT.CONTACT_FRICTIONLESS, np.flatnonzero(dims == 1)),
                        (CT.CONTACT_PYRAMIDAL if pyramidal else CT.CONTACT_ELLIPTIC, np.flatnonzero(dims > 1))):
        rows.add(DisableBit.CONTACT, kind, slots, contact_row_widths(m, dims[slots]))
        if not rows.disabled & (DisableBit.CONSTRAINT | DisableBit.CONTACT):
            addresses[slots] = [rows.starts[kind, slot] for slot in slots]
    return ConstraintLayout(tuple(rows.groups), _readonly(rows.types), _readonly(rows.ids), _readonly(addresses),
                            MappingProxyType(rows.starts), ne, nf, nl, len(rows.ids) - ne - nf - nl)


# The working set an automatic cap is sized with, per partition at one environment per partition. The step
# kernels size some scratch to the room left, so no closed form is exact; this one is meant to err high. Each
# row: the Jacobian, a second nv-wide row block (the island solve and its line search hold about one on a
# 30-dof hand), and 26 row vectors. Each contact slot: the 31 float32 of its fields (dist, pos, frame, friction,
# solref, solimp, ...) the constraint assembly reads beside the rows. Then one 8-slot block of the assembly's
# contact-row Jacobian scratch (10 nv + 10 float32 a slot) and the Newton Hessian (16 nv^2 + 40 nv bytes).
# Measured with the constraint assembly and the Newton (or island) solve built in the NKI simulator, largest
# cap that builds / cap this estimate gives: the quick-start hand on a plane (nv 30, two trees) 131 / 113,
# a 20-link chain (nv 26, one tree) 209 / 140, twelve free capsules (nv 72) 84 / 36.
_ROW_VECTORS = 26
_SLOT_FLOATS = 31
_JACOBIAN_BLOCK = 8


def contact_slot_bytes(nv, rows, slots):
    """Estimated bytes per partition of a step with ``rows`` constraint rows and ``slots`` contact slots, at
    one environment per partition; the automatic contact cap keeps it within ``PARTITION_BYTES``."""
    per_row = 2 * nv + _ROW_VECTORS
    block = min(slots, _JACOBIAN_BLOCK) * (10 * nv + 10)
    return 4 * (rows * per_row + _SLOT_FLOATS * slots + block) + 16 * nv**2 + 40 * nv


def automatic_contact_cap(m, counts):
    """The automatic contact-slot cap of a model, or -1 for none.

    The cap applies to a model with ``stat[layout_contact.AUTOMATIC_CAP]`` and no ``max_contact_points``
    numeric (a Sim on the simulator or trainium sets it, ``layout_contact.with_automatic_cap``). ``counts``
    maps each condim to its number of candidate contacts. A model whose rows, every candidate with a slot,
    fit the shared row working set of one partition (``sbuf_bytes <= PARTITION_BYTES`` at one environment
    per partition) is not capped: -1. Every other model is refused by the constraint assembly and the Newton
    solve, so it gets the largest cap, applied to each condim as a ``max_contact_points`` numeric is, whose
    slots and rows fit ``contact_slot_bytes``. An environment with more contacts keeps the deepest and sets
    ``CONTACT_OVERFLOW``. When even one slot does not fit, or contacts make no rows, it is -1 and the kernel
    build names the sizes.
    """
    if m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.CONTACT) or not counts:
        return -1
    base = len(_noncontact(m)[0].ids)
    widths = {dim: int(contact_row_widths(m, dim)) for dim in counts}

    def rows(cap):
        kept = {dim: min(count, cap) for dim, count in counts.items()}
        return base + sum(kept[dim] * widths[dim] for dim in kept), sum(kept.values())

    def fits(cap):
        return contact_slot_bytes(m.nv, *rows(cap)) <= PARTITION_BYTES

    low, high = 1, max(counts.values())
    if _bytes(m.nv, rows(high)[0]) <= PARTITION_BYTES or not fits(low):
        return -1
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if fits(middle) else (low, middle)
    return low


def make_constraint_layout(m):
    return m.cache(('constraint', 'layout'), lambda: _build(m))


def families(m):
    return tuple(family.name for family in make_constraint_layout(m).families)


def _sparse(mjm):
    return mjm.opt.jacobian == 1 or (mjm.opt.jacobian == 2 and mjm.nv >= 60)


def _destinations(mjm, source, m, info):
    """Map assembled C rows; use the limit state when a segment has scrubbed the signed unit Jacobian."""
    dest = np.empty(source.nefc, dtype=np.intp)
    types, ids = source.efc_type, source.efc_id
    contacts = types >= CT.CONTACT_FRICTIONLESS
    if np.any(contacts):
        rows = np.flatnonzero(contacts)
        contact = ids[rows]
        slots = layout_contact.slot_of_contact(mjm, source, m)[contact]
        kept = slots >= 0
        dest[rows] = -1
        dest[rows[kept]] = (info.contact_efc_address[slots[kept]] + rows[kept]
                            - source.contact.efc_address[contact[kept]])
    previous, offset = None, 0
    for row in np.flatnonzero(~contacts):
        kind, obj = key = (types[row], ids[row])
        offset = offset + 1 if key == previous else 0
        previous = key
        side = offset
        if kind == CT.LIMIT_JOINT and m.jnt_type[obj] != JointType.BALL:
            column = source.efc_J_rowadr[row] if _sparse(mjm) else row * m.nv + m.jnt_dofadr[obj]
            direction = source.efc_J[column]
            if abs(direction) == 1:
                side = int(direction < 0)
            elif not offset:
                lower = source.qpos[mjm.jnt_qposadr[obj]] - mjm.jnt_range[obj, 0]
                side = int(lower >= mjm.jnt_margin[obj])
        elif kind == CT.LIMIT_TENDON and not offset:
            lower = source.ten_length[obj] - mjm.tendon_range[obj, 0]
            side = int(lower >= mjm.tendon_margin[obj])
        dest[row] = info.starts[key] + side
    return dest


def _read(name, tail, mjm, source, m):
    info = make_constraint_layout(m)
    if name in ('efc_type', 'efc_id'):
        return getattr(info, name)
    shape = (info.nefc_max, *(m.nv if axis == 'nv' else axis for axis in tail))
    result = np.zeros(shape, dtype=bool if name == 'efc_active' else float)
    values = getattr(source, name, None)
    if not source.nefc or (values is None and name != 'efc_active'):
        return result
    dest = _destinations(mjm, source, m, info)
    rows = np.flatnonzero(dest >= 0)
    if name == 'efc_active':
        result[dest[rows]] = True
    elif name == 'efc_J' and _sparse(mjm):
        for row in rows:
            start = source.efc_J_rowadr[row]
            span = slice(start, start + source.efc_J_rownnz[row])
            result[dest[row], source.efc_J_colind[span]] = values[span]
    else:
        if name == 'efc_J':
            values = values[:source.nefc * m.nv]
        result[dest[rows]] = values.reshape(source.nefc, *shape[1:])[rows]
    return result


def _rows(m):
    return make_constraint_layout(m).nefc_max


def _field(name, tail=(), kind='real'):
    return FieldSpec(name, (_rows, *tail), kind, 'constraint', partial(_read, name, tail),
                     tile_tail=(lambda m: _rows(m) * m.nv,) if name == 'efc_J' else None)


FIELDS = (
    _field('efc_type', kind='int'), _field('efc_id', kind='int'), _field('efc_active', kind='bool'),
    _field('efc_J', ('nv',)), *(_field('efc_' + name) for name in
                                'pos margin frictionloss pos_imp invweight D aref force'.split()),
    _field('efc_solref', (2,)), _field('efc_solimp', (5,)),
    FieldSpec('solver_niter', (), 'int', 'solver', lambda mjm, source, m: source.solver_niter[0]),
)


def _bytes(nv, rows):
    return 4 * rows * nv + 88 * rows + 16 * nv**2 + 40 * nv


def sbuf_bytes(m, G=1):
    if isinstance(G, (bool, np.bool_)) or index(G) < 1:
        raise ValueError('G must be a positive integer')
    return int(G) * _bytes(m.nv, _rows(m))


def check_capacity(m, G=1, usable=PARTITION_BYTES):
    required = sbuf_bytes(m, G)
    if required > usable:
        raise ValueError(f'nefc_max={_rows(m)}, nv={m.nv}, G={G}: {required} bytes/partition exceeds '
                         f'{usable} available; reduce max_contact_points')
    return required
