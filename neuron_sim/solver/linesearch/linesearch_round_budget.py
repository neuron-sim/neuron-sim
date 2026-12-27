"""Per-environment evaluation cursor and allowance at Newton line-search entry."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="linesearch_round_budget",
    summary="Reset the evaluation cursor and remaining allowance at Newton line-search entry.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_linesearch_round_budget', ('first_budget', 'first_neval', 'round_budget'),
                  ('first_remaining', 'next_index', 'remaining'))


def emit(cx, round_budget, next_index, remaining):
    """Reset two writable int32 scalars before evaluating the origin (which costs one)."""
    tiles = (round_budget, next_index, remaining)
    if any(tile.shape != (1, 1) or cx.dtypes[tile.slot] != nl.int32 for tile in tiles):
        raise ValueError('expected int32 environment scalars')
    if len({tile.ref() for tile in tiles}) != 3:
        raise ValueError('entry budget and writable state must be distinct')
    cx.issue('fill', next_index, next_index, 0)
    cx.issue('copy', remaining, round_budget)


def build(m, G=1):
    """Exercise two entries on resident state. first_neval is the effective count."""
    cx = _conv.Context(G)
    first_budget, first_neval, round_budget, cursor, remaining, first_remaining = (
        cx.temp(1, 1, nl.int32) for _ in range(6))
    emit(cx, first_budget, cursor, remaining)
    cx.issue('add', cursor, cursor, first_neval)
    cx.issue('sub', remaining, remaining, cursor)
    cx.issue('copy', first_remaining, remaining)
    emit(cx, round_budget, cursor, remaining)
    outputs = (first_remaining.slot, cursor.slot, remaining.slot)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += 6

    @nki.jit
    def kernel(first_budget, first_neval, round_budget):
        slots = [nl.ndarray(shape, nl.int32, buffer=nl.sbuf) for shape in shapes]
        for slot, value in enumerate((first_budget, first_neval, round_budget)):
            nisa.dma_copy(dst=slots[slot], src=value)
        _conv.execute_ops(slots, ops)
        results = []
        for slot in outputs:
            value = nl.ndarray(shapes[slot], nl.int32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=value, src=slots[slot])
            results.append(value)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:3], ('int32',) * 3)
