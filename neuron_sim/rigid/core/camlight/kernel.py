"""Resident camera and light poses, specialized by attachment mode."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.rigid.core.camlight.static import BINDING, mode_groups
from neuron_sim.types import CamLightType as Mode
from neuron_sim.types import EnableBit


def coefficients(model):
    """Group-packed coefficient rows for the standalone or fused wrapper."""
    tables = {}
    for kind in ("cam", "light"):
        for mode, ids, _, _ in mode_groups(model, kind):
            suffix = {Mode.TRACK: "pos0", Mode.TRACKCOM: "poscom0"}.get(mode, "pos")
            tables[kind, mode, "offset"] = getattr(model, f"{kind}_{suffix}")[ids]
            if mode in (Mode.TRACK, Mode.TRACKCOM, Mode.FIXED):
                if mode == Mode.FIXED:
                    field = model.cam_quat if kind == "cam" else model.light_dir
                else:
                    field = model.cam_mat0 if kind == "cam" else model.light_dir0
                tables[kind, mode, "orientation"] = field[ids].reshape(len(ids), -1)
    return tables


def _unit(cx, owned):
    unit, length = emit_normalize3(cx, owned)
    cx.release(length)
    cx.release(owned)
    return unit


def _frame(cx, backward):
    zaxis = _unit(cx, backward)
    up = cx.temp(*zaxis.shape)
    cx.issue("fill", up, up, 0.)
    cx.issue("fill", up.cols(2), up.cols(2), 1.)
    xaxis = _unit(cx, _math.emit_cross(cx, up, zaxis))
    cx.release(up)
    yaxis = _unit(cx, _math.emit_cross(cx, zaxis, xaxis))
    matrix = cx.temp(zaxis.shape[0], 9)
    for col, axis in enumerate((xaxis, yaxis, zaxis)):
        for row in range(3):
            cx.issue("copy", matrix.cols(3 * row + col), axis.cols(row))
        cx.release(axis)
    return matrix


def emit(cx, model, constants):
    """Write resident output fields, borrowing the packed coefficient tiles."""
    if model.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("camlight: enableflags SLEEP (awake-body filtering)")
    for kind in ("cam", "light"):
        camera = kind == "cam"
        for mode, ids, bodies, targets in mode_groups(model, kind):
            tracking = mode in (Mode.TRACK, Mode.TRACKCOM)
            offset = constants[kind, mode, "offset"]
            if not tracking:
                matrix = conv.gather_static(cx, cx.fields["xmat"], bodies)
                offset = _math.emit_mat_vec(cx, matrix, offset)
                cx.release(matrix)
            base = conv.gather_static(cx, cx.fields["subtree_com" if mode == Mode.TRACKCOM else "xpos"], bodies)
            position = cx.binary("add", base, offset)
            cx.release(base)
            if not tracking:
                cx.release(offset)
            conv.scatter_static(cx, cx.fields[f"{kind}_xpos"], ids, position)

            if tracking:
                orientation = constants[kind, mode, "orientation"]
                if not camera:
                    orientation, length = emit_normalize3(cx, orientation)
                    cx.release(length)
            elif mode == Mode.FIXED:
                quat = conv.gather_static(cx, cx.fields["xquat"], bodies)
                local = constants[kind, mode, "orientation"]
                if camera:
                    product = _math.emit_quat_mul(cx, quat, local)
                    orientation = _math.emit_quat_to_mat(cx, product)
                    cx.release(product)
                else:
                    orientation = _math.emit_rotate(cx, local, quat)
                cx.release(quat)
            else:
                field = "xpos" if mode == Mode.TARGETBODY else "subtree_com"
                target = conv.gather_static(cx, cx.fields[field], targets)
                orientation = (_frame(cx, cx.binary("sub", position, target)) if camera
                               else cx.binary("sub", target, position))
                cx.release(target)
            cx.release(position)
            if not camera and not tracking:
                orientation = _unit(cx, orientation)
            conv.scatter_static(cx, cx.fields["cam_xmat" if camera else "light_xdir"], ids, orientation)
            if not (camera and tracking):
                cx.release(orientation)


def _build(model, group):
    cx = conv.Context(group)
    input_shapes = tuple((128, group, model.nbody, *tail) for tail in ((3,), (4,), (3, 3), (3,)))
    for name, width in zip(BINDING.reads, (3, 4, 9, 3), strict=True):
        cx.fields[name] = cx.temp(model.nbody, width)
    outputs = []
    for name, count, width in zip(BINDING.writes, (model.ncam,) * 2 + (model.nlight,) * 2, (3, 9, 3, 3), strict=True):
        if count:
            cx.fields[name] = cx.temp(count, width)
            outputs.append(name)
    tables = coefficients(model.cast(np.float32))
    constants = {key: cx.temp(*rows.shape) for key, rows in tables.items()}
    values = tuple(np.broadcast_to(rows, (128, group, *rows.shape)).copy() for rows in tables.values())
    constant_slots = tuple(tile.slot for tile in constants.values())
    emit(cx, model, constants)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    destinations = tuple(cx.fields[name].slot for name in outputs)
    output_shapes = tuple((128, group, model.ncam, 3, 3) if name == "cam_xmat" else shapes[cx.fields[name].slot]
                          for name in outputs)
    cx.instructions["DMA"] += len(input_shapes) + len(outputs) + len(values)

    @nki.jit
    def camlight_kernel(xpos, xquat, xmat, subtree_com):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((xpos, xquat, xmat, subtree_com)):
            nisa.dma_copy(dst=slots[index], src=field.reshape(shapes[index]))
        for index in range(len(values)):
            nisa.dma_copy(dst=slots[constant_slots[index]], src=conv.shared_constant(values[index]))
        conv.execute_ops(slots, ops)
        results = []
        for output in range(len(destinations)):
            index, shape = destinations[output], output_shapes[output]
            result = nl.ndarray(shape, dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index].reshape(shape))
            results.append(result)
        return tuple(results)

    bound = cx.slot_bytes
    if bound > conv.CAPACITY:
        raise conv.CapacityError(f"{bound} bytes/partition exceeds {conv.CAPACITY}")
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, bound,
                       camlight_kernel, input_shapes, output_names=tuple(outputs))


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive integer")
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
