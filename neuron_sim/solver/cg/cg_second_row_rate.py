# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched Jv with padded rows. compute the direction from resident history.
"""Second CG search input; lower the fused stream with _solver.execute_ops."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.cg import cg_next_direction as _cg_next_direction
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.linesearch import linesearch_row_rate as _linesearch_row_rate
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cg_second_row_rate",
    summary="Masked constraint row rate along the second CG search direction, built from resident history.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_cg_second_row_rate', ('efc_J', 'efc_active', 'grad', 'gradold', 'Mgrad', 'Mgradold', 'search'),
                  ('Jv',))


def emit(cx, efc_J, efc_active, grad, gradold, Mgrad, Mgradold, search):
    """Borrow the inputs and return one owned, masked row column."""
    beta, direction = _cg_next_direction.emit(cx, grad, gradold, Mgrad, Mgradold, search)
    cx.release(beta)
    rate = _linesearch_row_rate.emit(cx, efc_J, efc_active, direction)
    cx.release(direction)
    return rate


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(make_constraint_layout(m).nefc_max, m.nv, G))


def _build(rows, dofs, group):
    if not rows or not dofs:
        raise ValueError('standalone measurement requires nonempty tensor ports')
    cx = _conv.Context(group)
    inputs = (cx.temp(rows, dofs), cx.temp(rows, 1, nl.int32), *(cx.temp(dofs, 1) for _ in range(5)))
    result = emit(cx, *inputs).slot
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(efc_J, efc_active, grad, gradold, Mgrad, Mgradold, search):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((efc_J, efc_active, grad, gradold, Mgrad, Mgradold, search)):
            nisa.dma_copy(dst=slots[index], src=source)
        _solver.execute_ops(slots, ops)
        output = nl.ndarray(shapes[result], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[result])
        return output

    cx.instructions['DMA'] += len(inputs) + 1
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.float32, np.int32) + (np.float32,) * 5)
