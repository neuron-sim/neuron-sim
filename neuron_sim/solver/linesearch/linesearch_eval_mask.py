# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
"""MuJoCo 4.1.0 engine_solver.c: PrimalSearch evaluation accounting on packed NKI tiles."""

from operator import index

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="linesearch_eval_mask",
    summary="Packed bits saying which line-search evaluations run within each environment's budget.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_linesearch_eval_mask', ('evaluations', 'budget'), ('execute',))


def emit(cx, evaluations, budget):
    """Borrow raw row IDs (-1 suffix) and per-lane limit; return owned packed execution bits."""
    width, cols = evaluations.shape
    if (width < 1 or cols != 1 or budget.shape != (1, 1)
            or any(cx.dtypes[tile.slot] != nl.int32 for tile in (evaluations, budget))):
        raise ValueError('expected int32 evaluation column and one int32 budget per environment')
    execute = cx.temp(width, 1, nl.int32)
    allowed = cx.temp(1, 1, nl.int32)
    cx.issue('ge', execute, evaluations, 0)
    for column in range(width):
        bit = execute.rows(column, 1)
        cx.issue('ge', allowed, budget, column + 1)
        cx.issue('mul', bit, bit, allowed)
    cx.release(allowed)
    return execute


def build(m=None, G=1, *, width=None):
    width = index(width if width is not None else 2 + 3 * m.opt.ls_iterations)
    if width < 1:
        raise ValueError('expected positive replay width')
    cx = _conv.Context(G)
    inputs = cx.temp(width, 1, nl.int32), cx.temp(1, 1, nl.int32)
    output = emit(cx, *inputs).slot
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += 3

    @nki.jit
    def kernel(evaluations, budget):
        slots = [nl.ndarray(shape, nl.int32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=evaluations)
        nisa.dma_copy(dst=slots[1], src=budget)
        _conv.execute_ops(slots, ops)
        result = nl.ndarray(shapes[output], nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output])
        return result

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:2], (nl.int32, nl.int32))
