"""Reconstruct the pre-solve residual at the supplied second-step warm start."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.cg import cg_initial_row_residual as _cg_initial_row_residual
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="second_step_warm_residual",
    summary="Reconstruct the masked pre-solve row residual at the supplied second-step warm start.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_second_step_warm_residual', ('qacc_warmstart', 'efc_J', 'efc_aref', 'efc_active'), ('Jaref',))


def emit(cx, qacc_warmstart, efc_J, efc_aref, efc_active):
    """Borrow the current rows and warm start; return an owned masked residual."""
    return _cg_initial_row_residual.emit(cx, qacc_warmstart, efc_J, efc_aref, efc_active)


def build(m, G=1):
    cx = _conv.Context(G)
    rows = make_constraint_layout(m).nefc_max
    inputs = (cx.temp(m.nv, 1), cx.temp(rows, m.nv), cx.temp(rows, 1), cx.temp(rows, 1, nl.int32))
    result = emit(cx, *inputs).slot
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + 1

    @nki.jit
    def kernel(qacc_warmstart, efc_J, efc_aref, efc_active):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((qacc_warmstart, efc_J, efc_aref, efc_active)):
            nisa.dma_copy(dst=slots[index], src=source)
        _matvec.execute_ops(slots, ops)
        output = nl.ndarray(shapes[result], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[result])
        return output

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:len(inputs)], (np.float32, np.float32, np.float32, np.int32))
