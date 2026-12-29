"""Private friction-only assembly: the friction rows stay resident and feed the constraint finish directly."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.core import constraint_finish as _constraint_finish
from neuron_sim.runtime import conv as _conv
from neuron_sim.constraint.core.constraint_friction import kernel as constraint_friction
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="friction_finish",
    summary="Friction-only constraint rows assembled and finished in one resident kernel.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_friction_finish', ('qvel', 'ten_J'),
                  (*constraint_friction.BINDING.writes, *_constraint_finish.BINDING.writes))


def emit(cx, model, constants):
    """Consume the friction rows' constant tiles; keep the completed rows resident for the finish."""
    constraint_friction.emit(cx, model, constants)
    for _, _, tile in constants:
        cx.release(tile)
    _constraint_finish.emit(cx, model)


def build(model, G=1):
    return model.cache((__name__, G), lambda: _build(model, G))


def _build(model, group):
    layout = make_constraint_layout(model)
    if not layout.nf or layout.nf != layout.nefc_max or not model.ntendon or not model.nv:
        raise ValueError('expected a friction-only layout with DOFs and tendons')
    cx = _conv.Context(group)
    cx.fields['qvel'] = cx.temp(model.nv, 1)
    cx.fields['ten_J'] = cx.temp(model.ntendon, model.nv)
    widths = {'efc_J': model.nv, 'efc_solref': 2, 'efc_solimp': 5}
    for field in BINDING.writes:
        cx.fields[field] = cx.temp(layout.nf, widths.get(field, 1))
    constants, loads = [], []
    for field, first, values in constraint_friction.constant_blocks(model):
        tile = cx.temp(*values.shape)
        constants.append((field, first, tile))
        loads.append((tile.slot, np.broadcast_to(values, cx.shapes[tile.slot]).astype(np.float32)))
    emit(cx, model, constants)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    destinations = tuple(cx.fields[field].slot for field in BINDING.writes)
    cx.instructions['DMA'] += 2 + len(loads) + len(destinations)

    @nki.jit
    def kernel(qvel, ten_J):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[0], src=qvel)
        nisa.dma_copy(dst=slots[1], src=ten_J)
        for slot, values in loads:
            nisa.dma_copy(dst=slots[slot], src=_conv.shared_constant(values))
        _constraint_finish.execute_ops(slots, ops)
        outputs = []
        for slot in destinations:
            output = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[slot])
            outputs.append(output)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:2])
