"""Mask-only broadphase for fused height-field pair consumers."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.contact.core.broadphase import kernel as broadphase
from neuron_sim.contact.core.broadphase import static
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="hfield_pair_broadphase",
    summary="Mask-only broadphase for fused height-field pair consumers.",
    reference=(),
    kernel=("build", "BINDING", "execute_ops", "coefficients", "emit", "sbuf_bytes"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

BINDING = Binding('hfield_pair_broadphase', static.BINDING.reads, ('pair_hit',))
execute_ops = broadphase.execute_ops


def coefficients(model):
    """Local boxes and pair bounds indexed by the static table's real candidate starts."""
    return static.coefficients(model.cast(np.float32))[:2]


def emit(cx, model, constants):
    """Borrow pose, mask and coefficient tiles without touching any resident geom IDs."""
    fields = cx.fields
    cx.fields = {name: fields[name] for name in (*BINDING.reads, *BINDING.writes)}
    try:
        broadphase.emit(cx, model.cast(np.float32), constants)
    finally:
        cx.fields = fields


def _build(model, group):
    cx = _conv.Context(group)
    local, bounds = coefficients(model)
    if not len(bounds):
        @nki.jit
        def empty(anchor):
            return anchor

        return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, 0,
                            empty, ((128, group, model.nbody, 4),), input_names=('xquat',), output_names=('xquat',))

    cx.fields['geom_xpos'] = cx.temp(model.ngeom, 3)
    cx.fields['geom_xmat'] = cx.temp(model.ngeom, 9)
    cx.fields['pair_hit'] = cx.temp(len(bounds), 1, nl.int32)
    constants = (cx.temp(*local.shape), cx.temp(*bounds.shape))
    values = tuple(np.broadcast_to(array, cx.shapes[tile.slot]).copy()
                   for array, tile in zip((local, bounds), constants, strict=True))
    emit(cx, model, constants)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += 5

    @nki.jit
    def kernel(position, matrix):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        nisa.dma_copy(dst=slots[0], src=position)
        nisa.dma_copy(dst=slots[1], src=matrix)
        for index in range(2):
            nisa.dma_copy(dst=slots[3 + index], src=_conv.shared_constant(values[index]))
        execute_ops(slots, ops)
        hit = nl.ndarray(shapes[2], nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=hit, src=slots[2])
        return hit

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:2])


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
