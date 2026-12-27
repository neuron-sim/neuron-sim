"""Second-round CG direction from two resident gradient pairs and the previous search."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.solver.cg.cg_next_direction import emit
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cg_history_direction",
    summary="Compute the second-round CG direction from two gradient pairs and the previous search.",
    reference=(),
    kernel=("build", "BINDING"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_cg_history_direction', ('grad', 'gradold', 'Mgrad', 'Mgradold', 'search'), ('beta', 'next_search'))


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m.nv, G))


def _build(dofs, group):
    cx = _conv.Context(group)
    inputs = tuple(cx.temp(dofs, 1) for _ in BINDING.reads)
    results = emit(cx, *inputs)
    sources = tuple(tile.slot for tile in inputs if tile.shape[0])
    outputs = tuple(tile.slot for tile in results if tile.shape[0])
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(sources) + len(outputs)

    @nki.jit
    def kernel(grad=None, gradold=None, Mgrad=None, Mgradold=None, search=None):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) if shape[2] else None for shape in shapes]
        fields = (grad, gradold, Mgrad, Mgradold, search)
        for index in sources:
            nisa.dma_copy(dst=slots[index], src=fields[index])
        _solver.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    built = _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                         kernel, tuple(shapes[index] for index in sources), input_names=BINDING.reads if dofs else (),
                         output_names=BINDING.writes if dofs else ('beta',))
    built.returns_tuple = True      # the function returns a tuple, a single output included
    return built
