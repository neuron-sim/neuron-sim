"""Hand off the accepted CG point without retaining a line-search trial."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.cg import cg_advance_trial as _cg_advance_trial, cg_initial_row_residual as _cg_initial_row_residual
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.linesearch import linesearch_row_rate as _linesearch_row_rate
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cg_accepted_residual",
    summary="Advance the accepted CG point and return its acceleration and row residual.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_cg_accepted_residual', ('qacc', 'search', 'alpha', 'efc_J', 'efc_aref', 'efc_active'),
                  ('qacc', 'Jaref'))


def emit(cx, qacc, search, alpha, efc_J, efc_aref, efc_active):
    """Borrow current rows and the decided step; return owned acceleration and residual."""
    initial = _cg_initial_row_residual.emit(cx, qacc, efc_J, efc_aref, efc_active)
    slope = _linesearch_row_rate.emit(cx, efc_J, efc_active, search)
    accepted = _cg_advance_trial.emit(cx, qacc, initial, search, slope, alpha)
    cx.release(initial)
    cx.release(slope)
    return accepted


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m.nv, make_constraint_layout(m).nefc_max, G))


def _build(dofs, rows, group):
    cx = _conv.Context(group)
    inputs = (cx.temp(dofs, 1), cx.temp(dofs, 1), cx.temp(1, 1), cx.temp(rows, dofs),
              cx.temp(rows, 1), cx.temp(rows, 1, nl.int32))
    outputs = emit(cx, *inputs)
    sources = tuple(tile.slot for tile in inputs if all(tile.shape))
    destinations = tuple(tile.slot for tile in outputs if all(tile.shape))
    names = tuple(name for name, tile in zip(BINDING.writes, outputs, strict=True) if all(tile.shape))
    if not destinations:
        empty = cx.temp(1, 1)
        cx.issue('fill', empty, empty, 0.)
        destinations, names = (empty.slot,), ('_empty',)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(sources) + len(destinations)

    @nki.jit
    def kernel(arg0, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if shape[2] and shape[3] else None
                 for index, shape in enumerate(shapes)]
        for port, index in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=args[port])
        _matvec.execute_ops(slots, ops)
        results = []
        for index in destinations:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    dtypes = (np.float32,) * 5 + (np.int32,)
    built = _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak, kernel,
                         tuple(shapes[index] for index in sources), tuple(dtypes[index] for index in sources),
                         tuple(BINDING.reads[index] for index in sources), names)
    built.returns_tuple = True      # the function returns a tuple, a single output included
    return built
