"""Commit the trial activity column alongside the Newton endpoint, using the same source index."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.newton.newton_stop_commit import execute_ops
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="newton_rejected_limit",
    summary="Commit the trial constraint activity column selected by the line-search source index.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_newton_rejected_limit', ('source_index', 'active_records'), ('active',))


def emit(cx, source_index, records):
    """Borrow chronological activity columns; return an owned int32 column.

    Record zero is the start. The index names an evaluated record in each lane.
    """
    if not records or source_index.shape != (1, 1) or cx.dtypes[source_index.slot] != nl.int32:
        raise ValueError('expected a per-environment int32 index and at least the start record')
    rows, width = records[0].shape
    if width != 1 or any(tile.shape != (rows, 1) or cx.dtypes[tile.slot] != nl.int32 for tile in records):
        raise ValueError('activity records must be matching int32 columns')
    result = cx.temp(rows, 1, nl.int32)
    if rows:
        cx.issue('copy', result, records[0])
        for offset, trial in enumerate(records[1:], 1):
            take = cx.binary('ge', source_index, offset)
            cx.ops.append(('newton_commit', result.ref(), trial.ref(), take.ref()))
            cx.instructions['Vector'] += 1
            cx.release(take)
    return result


def build(m, G=1):
    cx = _conv.Context(G)
    count, rows = max(2, m.opt.ls_iterations), make_constraint_layout(m).nefc_max
    if not rows:
        raise ValueError('standalone limit commit requires constraint slots')
    source = cx.temp(1, 1, nl.int32)
    bank = cx.temp(count * rows, 1, nl.int32)
    output = emit(cx, source, [bank.rows(offset * rows, rows) for offset in range(count)]).slot
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += 3

    @nki.jit
    def kernel(source_index, active_records):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[source.slot], src=source_index)
        nisa.dma_copy(dst=slots[bank.slot], src=active_records)
        execute_ops(slots, ops)
        result = nl.ndarray(shapes[output], nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output])
        return result

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:2], ('int32', 'int32'))
