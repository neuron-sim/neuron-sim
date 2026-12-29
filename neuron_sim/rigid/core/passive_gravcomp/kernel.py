"""Project static body loads at the current centers of mass."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_apply_ft
from neuron_sim.rigid.core.passive_gravcomp.static import BINDING, body_ids
from neuron_sim.types import DisableBit, EnableBit


def _bodies(model):
    if model.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("passive_gravcomp: enableflags SLEEP")
    disabled = model.opt.disableflags
    if (not model.nv or not any(model.opt.gravity) or disabled & DisableBit.GRAVITY
            or (disabled & DisableBit.SPRING and disabled & DisableBit.DAMPER)):
        return ()
    return body_ids(model)


def emit(cx, model, constants):
    """Append to resident fields; constants is (packed_force,) or empty."""
    bodies = _bodies(model)
    if not model.nv:
        return
    output = cx.fields["qfrc_gravcomp"]
    if not len(bodies):
        cx.issue("fill", output, output, 0.)
        return
    force, = constants
    points = conv.gather_static(cx, cx.fields["xipos"], bodies)
    torque = cx.temp(len(bodies), 3)
    cx.issue("fill", torque, torque, 0.)
    result = emit_apply_ft(cx, model, cx.fields["cdof"], cx.fields["subtree_com"], force, torque, points, bodies)
    cx.issue("copy", output, result)
    for tile in (result, torque, points):
        cx.release(tile)


def _build(model, group):
    model = model.cast(np.float32)
    bodies = _bodies(model)
    cx = conv.Context(group)
    active = bool(len(bodies))
    inputs = BINDING.reads if active else ()
    if active:
        for name, rows, width in zip(inputs, (model.nbody, model.nv, model.nbody), (3, 6, 3), strict=True):
            cx.fields[name] = cx.temp(rows, width)
    output = cx.temp(max(1, model.nv), 1)
    cx.fields["qfrc_gravcomp"] = output
    constants = ()
    values = None
    if active:
        force = cx.temp(len(bodies), 3)
        constants = (force,)
        weights = model.body_mass[bodies] * model.body_gravcomp[bodies]
        values = np.broadcast_to(-model.opt.gravity * weights[:, None], cx.shapes[force.slot]).copy()
    emit(cx, model, constants)
    if not model.nv:
        cx.issue("fill", output, output, 0.)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    out_index = output.slot
    out_shape = shapes[out_index][:3]
    cx.instructions["DMA"] += len(inputs) + len(constants) + 1

    @nki.jit
    def gravcomp_kernel(xipos=None, cdof=None, subtree_com=None):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        fields = (xipos, cdof, subtree_com)
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=fields[index])
        if active:
            nisa.dma_copy(dst=slots[out_index + 1], src=conv.shared_constant(values))
        conv.execute_ops(slots, ops)
        result = nl.ndarray(out_shape, dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[out_index].reshape(out_shape))
        return result

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                       cx.peak, gravcomp_kernel, shapes[:len(inputs)], input_names=inputs,
                       output_names=BINDING.writes if model.nv else ("_empty",))


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive integer")
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
