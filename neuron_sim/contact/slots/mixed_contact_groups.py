"""Import capped and uncapped groups from one pre-truncation contact stream."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.slots.capped_contact_import import kernel as capped
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.slots import mixed_width_contact_import as fixed
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="mixed_contact_groups",
    summary="Import one uncapped and one capped condim group from a single contact stream into the slot banks.",
    reference=(),
    kernel=("build", "REAL", "KEYS", "PACKED_KEYS", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    standalone=True,
)

REAL = dict(pos=3, dist=1, frame=9, friction=5, solref=2, solimp=5, includemargin=1, solreffriction=2)
KEYS = dict(geom=2, dim=1, cand=1, efc_address=1)
PACKED_KEYS = dict(KEYS, active=1, valid=1)
BINDING = Binding('mixed_contact_groups', ('candidate_points', 'candidate_active', 'packed_real', 'packed_keys',
                  'slot_real', 'slot_keys', 'diagnostics'), ('slot_real', 'slot_keys', 'diagnostics'))


def _fields(bank, widths):
    fields, start = {}, 0
    for name, width in widths.items():
        fields[name] = bank.cols(start, width)
        start += width
    return fields


def _row(cx, column):
    row = cx.temp(1, column.shape[0], nl.int32)
    for index in range(column.shape[0]):
        cx.issue('copy', row.cols(index), column.rows(index, 1))
    return row


def emit(cx, layout, candidates, active, packed_real, packed_keys, slot_real, slot_keys, diag):
    """Update borrowed slot banks and diagnostics in place; group offsets are model constants.

    Packed valid marks physical C rows; active is the narrower mask used for
    uncapped point matching. Packed cand is a source identity, not a slot.
    """
    capacities = {int(dim): int(np.count_nonzero(layout.contact_dim == dim)) for dim in set(layout.pair_dim)}
    counts = {dim: sum(width for key, ranges in layout.candidates.items() if key[2] == dim
                       for _, _, width in ranges) for dim in capacities}
    uncapped = [dim for dim, size in capacities.items() if size == counts[dim]]
    if len(capacities) != 2 or len(uncapped) != 1:
        raise ValueError('expected one uncapped and one capped contact group')
    fixed_dim, = uncapped
    capped_dim, = capacities.keys() - {fixed_dim}
    records = _fields(packed_real, REAL) | _fields(packed_keys, PACKED_KEYS)
    slots = _fields(slot_real, REAL) | _fields(slot_keys, KEYS)
    target = dict(slots)
    for name in ('cand', 'dim', 'efc_address'):
        target[name] = _row(cx, slots[name])
    address = _row(cx, records['efc_address'])
    present = cx.temp(*records['active'].shape, nl.int32)
    cx.issue('mul', present, records['active'], records['valid'])
    source = dict(records, points=packed_real.cols(0, 13), efc_address=address, active=present)
    count = fixed.emit(cx, layout, fixed_dim, candidates, active, source, target)
    for tile in (count, address, present):
        cx.release(tile)
    for name in ('cand', 'dim', 'efc_address'):
        for index in range(layout.ncon_max):
            cx.issue('copy', slots[name].rows(index, 1), target[name].cols(index))
        cx.release(target[name])
    first = int(np.searchsorted(layout.contact_dim, capped_dim))
    capped.emit(cx, records['valid'], records, first, capacities[capped_dim], capped_dim, slots,
                diag.cols(0), diag.cols(1), diag.cols(2, diag.shape[1] - 2))


def _build(m, groups, rows):
    layout = make_contact_layout(m)
    cx = _conv.Context(groups)
    slots = layout.ncon_max
    counters = getattr(m, 'noverflow', flags.counter_count())
    inputs = (cx.temp(layout.ncand, 13), cx.temp(layout.ncand, 1, nl.int32), cx.temp(rows, sum(REAL.values())),
              cx.temp(rows, sum(PACKED_KEYS.values()), nl.int32), cx.temp(slots, sum(REAL.values())),
              cx.temp(slots, sum(KEYS.values()), nl.int32), cx.temp(1, 2 + counters, nl.int32))
    emit(cx, layout, *inputs)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(tile.slot for tile in inputs[-3:])

    @nki.jit
    def kernel(points, active, records, record_keys, prior, prior_keys, diagnostics):
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((points, active, records, record_keys, prior, prior_keys, diagnostics)):
            nisa.dma_copy(dst=tiles[index], src=source)
        capped.execute_ops(tiles, ops, fixed.execute_ops)
        result = []
        for index in outputs:
            dest = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=tiles[index])
            result.append(dest)
        return tuple(result)

    cx.instructions['DMA'] += len(inputs) + len(outputs)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, groups, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], tuple(np.dtype(types[tile.slot]) for tile in inputs))


def build(m, G=1, *, nrecord=None):
    rows = make_contact_layout(m).ncand if nrecord is None else nrecord
    if rows < 1:
        raise ValueError('packed bank needs at least one physical row; mark unused rows invalid')
    return m.cache((__name__, G, rows), lambda: _build(m, G, rows))
