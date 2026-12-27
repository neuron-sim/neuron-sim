"""Restore complete records using the caller's current record-to-slot map."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.slots import gather_contact_rowadr as _gather_contact_rowadr
from neuron_sim.contact.slots.scatter_contact_geometry import kernel as _scatter_contact_geometry
from neuron_sim.types import Binding
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_record_unpack",
    summary="Restore complete dense contact records from fixed-slot fields using the current record-to-slot map.",
    reference=(),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    standalone=True,
)

_NAMES = ('geom', 'dist', 'pos', 'frame', 'friction', 'solref', 'solimp', 'includemargin')
_WIDTHS = (2, 1, 3, 9, 5, 2, 5, 1)
BINDING = Binding('contact_record_unpack', ('record_to_slot', *('contact_' + name for name in _NAMES),
                                            'contact_dim', 'efc_address'),
                  ('dense_count', *('dense_' + name for name in (*_NAMES, 'dim', 'efc_address'))))


def execute_ops(tiles, ops, lower=_conv.execute_ops):
    def lower_rows(tiles, ops):
        _gather_contact_rowadr.execute_ops(tiles, ops, lower)

    _scatter_contact_geometry.execute_ops(tiles, ops, lower_rows)


def emit(cx, record_to_slot, geom, dist, pos, frame, friction, solref, solimp, includemargin, dim, efc_address):
    """Borrow current map [1,R], slot fields [S,W] and int rows [1,S].

    Return owned count and min(R,S) packed rows in original record order.
    The first eight dense fields have zero tails; dim and address have -1 tails.
    Nonnegative map entries must name distinct live slots; -1 entries are omitted.
    """
    slots, records = geom.shape[0], record_to_slot.shape[1]
    fields = geom, dist, pos, frame, friction, solref, solimp, includemargin
    if (record_to_slot.shape != (1, records) or dim.shape != (1, slots) or efc_address.shape != dim.shape
            or any(field.shape != (slots, width) for field, width in zip(fields, _WIDTHS, strict=True))
            or any(cx.dtypes[field.slot] != nl.int32 for field in (record_to_slot, geom, dim, efc_address))
            or any(cx.dtypes[field.slot] != nl.float32 for field in fields[1:])):
        raise ValueError('expected current inverse map and ten complete fixed-slot fields')

    capacity = min(slots, records)
    count = cx.temp(1, 1, nl.int32)
    cx.issue('fill', count, count, 0)
    if not capacity:
        return (count, *(cx.temp(0, tile.shape[1], cx.dtypes[tile.slot]) for tile in fields),
                cx.temp(1, 0, nl.int32), cx.temp(1, 0, nl.int32))

    compact, ordinal, match = (cx.temp(1, capacity, nl.int32) for _ in range(3))
    cx.issue('fill', compact, compact, -1)
    for row in range(capacity):
        rank = ordinal.cols(row)
        cx.issue('fill', rank, rank, row)
    keep = cx.temp(1, 1, nl.int32)
    for row in range(records):
        source = record_to_slot.cols(row)
        cx.ops.append(('record_eq', match.ref(), ordinal.ref(), count.ref()))
        cx.ops.append(('copy_row_if', compact.ref(), source.ref(), match.ref()))
        cx.instructions['Vector'] += 2
        cx.issue('ge', keep, source, 0)
        cx.issue('add', count, count, keep)
    for tile in (keep, match, ordinal):
        cx.release(tile)

    index, valid = (cx.temp(capacity, 1, nl.int32) for _ in range(2))
    cx.ops.append(('geometry_slot_column', index.ref(), compact.ref(), None))
    cx.instructions['Vector'] += 1
    cx.issue('ge', valid, index, 0)
    dense = gather.emit(cx, valid, index, *fields)
    cx.release(valid)
    cx.release(index)
    integers = tuple(_gather_contact_rowadr.emit(cx, field, compact) for field in (dim, efc_address))
    cx.release(compact)
    return count, *dense, *integers


def _build(slots, records, group):
    cx = _conv.Context(group)
    physical = max(slots, 1)
    types = (nl.int32, nl.int32, *(nl.float32 for _ in _WIDTHS[1:]), nl.int32, nl.int32)
    ports = ((1, max(records, 1)), *((physical, width) for width in _WIDTHS), (1, physical), (1, physical))
    inputs = tuple(cx.temp(*shape, dtype) for shape, dtype in zip(ports, types, strict=True))
    if slots and records:
        outputs = emit(cx, *inputs)
    else:
        outputs = tuple(cx.temp(1, width, dtype) for width, dtype in zip((1, *_WIDTHS, 1, 1), types, strict=True))
        for tile in outputs:
            cx.issue('fill', tile, tile, -1 if tile in outputs[-2:] else 0)
    targets = tuple(tile.slot for tile in outputs)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(record_to_slot, contact_geom, contact_dist, contact_pos, contact_frame, contact_friction,
               contact_solref, contact_solimp, contact_includemargin, contact_dim, efc_address):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        if slots and records:
            for index, source in enumerate((record_to_slot, contact_geom, contact_dist, contact_pos, contact_frame,
                                            contact_friction, contact_solref, contact_solimp, contact_includemargin,
                                            contact_dim, efc_address)):
                nisa.dma_copy(dst=tiles[index], src=source)
        execute_ops(tiles, ops)
        result = []
        for index in targets:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[index])
            result.append(out)
        return tuple(result)

    cx.instructions['DMA'] += len(outputs) + (len(inputs) if slots and records else 0)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], tuple(np.dtype(dtype) for dtype in types))


def build(m, G=1, nrecord=None):
    """Specialize private query ports by capacity, never by the contents of a frame."""
    slots = make_contact_layout(m).ncon_max
    records = slots if nrecord is None else nrecord
    if records < 0:
        raise ValueError('nrecord must be nonnegative')
    return m.cache((__name__, G, records), lambda: _build(slots, records, G))
