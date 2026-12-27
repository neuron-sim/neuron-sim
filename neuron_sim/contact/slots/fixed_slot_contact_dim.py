"""Read per-pair dimensions for queries into uncapped contact slots."""

from collections import defaultdict

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.slots.contact_sensor_gather import emit as gather
from neuron_sim.contact.slots.contact_sensor_gather import execute_ops
from neuron_sim.contact.slots.uncapped_contact_slot_indices import slot_index
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="fixed_slot_contact_dim",
    summary="Read the validity and condim of queried uncapped contact slots from per-pair dimensions.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('fixed_slot_contact_dim', ('slot', 'valid', 'pair_dim'), ('contact_valid', 'contact_dim'))


def emit(cx, layout, slot, valid, pair_dim):
    """Borrow query IDs/flags and positive pair dimensions; return owned validity and dim.

    Enabled IDs index the fixed slot layout. Capped groups have no fixed owner.
    Disabled queries (including padding) and ownerless slots return (0, 0).
    """
    if pair_dim.shape != (layout.npair, 1) or cx.dtypes[pair_dim.slot] != nl.int32:
        raise ValueError('expected one int32 dimension per geometry pair')
    groups = defaultdict(list)
    for (*_, dim), entries in layout.candidates.items():
        groups[dim].extend(entries)
    fields = cx.temp(layout.ncon_max, 1, nl.int32)
    for dim, entries in groups.items():
        start, stop = layout.contact_dim.searchsorted([dim, dim + 1])
        if stop - start != sum(width for _, _, width in entries):
            if stop > start:
                rows = fields.rows(int(start), int(stop - start))
                cx.issue('fill', rows, rows, 0)
            continue
        position = 0
        for pair, _, width in sorted(entries, key=lambda entry: entry[1]):
            for _ in range(width):
                row = slot_index(int(start), position)
                cx.issue('copy', fields.rows(row, 1), pair_dim.rows(pair, 1))
                position += 1
    result, = gather(cx, valid, slot, fields)
    cx.release(fields)
    present = cx.temp(*result.shape, nl.int32)
    cx.issue('ge', present, result, 1)
    return present, result


def _build(layout, group):
    cx = _conv.Context(group)
    inputs = tuple(cx.temp(size, 1, nl.int32) for size in (layout.ncon_max, layout.ncon_max, layout.npair))
    present, result = emit(cx, layout, *inputs)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = (present.slot, result.slot)

    @nki.jit
    def kernel(slot, valid, pair_dim):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((slot, valid, pair_dim)):
            nisa.dma_copy(dst=tiles[index], src=source)
        execute_ops(tiles, ops)
        outputs = tuple(nl.ndarray(shapes[index], nl.int32, buffer=nl.shared_hbm) for index in targets)
        for index, target in enumerate(targets):
            nisa.dma_copy(dst=outputs[index], src=tiles[target])
        return outputs

    cx.instructions['DMA'] += 5
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:3], (np.int32,) * 3)


def build(m, G=1):
    """Build a physical-batch kernel for private query tiles, not a simulation stage."""
    return m.cache((__name__, G), lambda: _build(make_contact_layout(m), G))
