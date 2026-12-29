"""Inertia-box fluid loads on all massive bodies, projected into DOF space."""

from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.rigid.core.passive_fluid.static import BINDING, inertia_boxes
from neuron_sim.types import DisableBit, EnableBit


def _geometry(model):
    if model.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("passive_fluid: enableflags SLEEP")
    bodies, box = inertia_boxes(model)
    flags = model.opt.disableflags
    active = (model.nv and len(bodies) and not (flags & DisableBit.SPRING and flags & DisableBit.DAMPER)
              and (model.opt.viscosity > 0 or model.opt.density > 0))
    return bodies, box, active


def coefficients(model):
    """Resident constant order: nonzero wind, viscosity, density (omit inactive terms)."""
    bodies, box, active = _geometry(model)
    tables = []
    if active:
        if model.opt.wind.any():
            tables.append(np.broadcast_to(model.opt.wind, (len(bodies), 3)))
        if model.opt.viscosity > 0:
            diameter = box.mean(axis=1, keepdims=True)
            factor = -np.pi * model.opt.viscosity * diameter
            tables.append(np.concatenate([factor * diameter * diameter] * 3 + [3 * factor] * 3, axis=1))
        if model.opt.density > 0:
            left, right = box[:, [1, 0, 0]], box[:, [2, 2, 1]]
            spin = -model.opt.density / 64 * box * (left**4 + right**4)
            tables.append(np.concatenate((spin, -0.5 * model.opt.density * left * right), axis=1))
    return tuple(tables)


def emit(cx, model, constants):
    bodies, _, active = _geometry(model)
    if not model.nv:
        return
    output = cx.fields["qfrc_fluid"]
    if not active:
        cx.issue("fill", output, output, 0.)
        return

    position, matrix, motion, com, cdof = (cx.fields[name] for name in BINDING.reads)
    points, rotation, velocity = (conv.gather_static(cx, tile, bodies) for tile in (position, matrix, motion))
    root = conv.gather_static(cx, com, model.body_rootid[bodies])
    offset = cx.binary("sub", points, root)
    cx.release(root)
    local = _math.emit_transform_motion(cx, velocity, offset, rotation)
    cx.release(offset)
    cx.release(velocity)

    tables = iter(constants)
    if model.opt.wind.any():
        wind = _math.emit_mat_t_vec(cx, rotation, next(tables))
        cx.issue("sub", local.cols(3, 3), local.cols(3, 3), wind)
        cx.release(wind)
    viscous = cx.binary("mul", local, next(tables)) if model.opt.viscosity > 0 else None
    if model.opt.density > 0:
        drag = cx.temp(*local.shape)
        cx.issue("mask_bits", drag, local, 0x7fffffff)
        cx.issue("mul", drag, drag, next(tables))
        cx.issue("mul", drag, drag, local)
        if viscous is not None:
            cx.issue("add", drag, drag, viscous)
            cx.release(viscous)
        load = drag
    else:
        load = viscous
    cx.release(local)
    force = _math.emit_mat_vec(cx, rotation, load.cols(3, 3))
    torque = _math.emit_mat_vec(cx, rotation, load.cols(0, 3))
    cx.release(rotation)
    cx.release(load)
    result = _math.emit_apply_ft(cx, model, cdof, com, force, torque, points, bodies)
    cx.issue("copy", output, result)
    for tile in (result, points, torque, force):
        cx.release(tile)


def _build(model, group):
    model = model.cast(np.float32)
    cx = conv.Context(group)
    body = model.nbody
    inputs = tuple((128, group, *tail) for tail in ((body, 3), (body, 3, 3), (body, 6), (body, 3), (model.nv, 6)))
    values = tuple(np.broadcast_to(table, (128, group, *table.shape)).astype(np.float32)
                   for table in coefficients(model))
    reads = len(inputs) if values else 0
    for name, shape in zip(BINDING.reads[:reads], inputs[:reads], strict=True):
        cx.fields[name] = cx.temp(body if name != "cdof" else model.nv, prod(shape[3:]))
    constants = tuple(cx.temp(*value.shape[2:]) for value in values)
    if model.nv:
        output = cx.fields["qfrc_fluid"] = cx.temp(model.nv, 1)
    emit(cx, model, constants)
    bound = cx.slot_bytes
    if bound > conv.CAPACITY:
        raise conv.CapacityError(f"{bound} bytes/partition exceeds {conv.CAPACITY}")
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions["DMA"] += reads + len(values) + bool(model.nv)
    output_shape = (128, group, model.nv)
    output_index = output.slot if model.nv else None

    @nki.jit
    def fluid_kernel(position=None, matrix=None, velocity=None, com=None, cdof=None):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        fields = (position, matrix, velocity, com, cdof)
        for index in range(reads):
            nisa.dma_copy(dst=slots[index], src=fields[index].reshape(shapes[index]))
        for index in range(len(values)):
            nisa.dma_copy(dst=slots[reads + index], src=conv.shared_constant(values[index]))
        conv.execute_ops(slots, ops)
        if output_index is None:
            return ()
        result = nl.ndarray(output_shape, dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output_index].reshape(output_shape))
        return result

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, bound,
                       fluid_kernel, inputs[:reads], input_names=BINDING.reads[:reads],
                       output_names=BINDING.writes if model.nv else ())


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive integer")
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
