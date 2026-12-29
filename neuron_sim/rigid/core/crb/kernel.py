"""Composite rigid-body inertia and lower-CSR mass on resident SBUF tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_inert_mul
from neuron_sim.rigid.core.crb.static import BINDING, indices
from neuron_sim.types import EnableBit


def _mass_block(cx, model, composite, motion, mass, rows, cols):
    inertia = conv.gather_static(cx, composite, model.dof_bodyid[rows])
    left = conv.gather_static(cx, motion, rows)
    applied = emit_inert_mul(cx, inertia, left)
    cx.release(inertia)
    cx.release(left)
    right = conv.gather_static(cx, motion, cols)
    cx.issue('mul', applied, applied, right)
    cx.issue('sum_cols', mass, applied)
    cx.release(right)
    cx.release(applied)


def _blocks(cx, model):
    """Peak per entry: borrowed inertia/motion (16), four vec3s and joined force (18)."""
    limit = (conv.CAPACITY - cx.live) // (4 * cx.G * 34)
    if model.nC <= limit:
        return [(0, model.nC)]
    blocks = []
    start = end = 0
    for width in model.M_rownnz:
        if width > limit:
            raise conv.CapacityError(f'crb: one CSR row of {width} exceeds block limit {limit}')
        if end + width - start > limit:
            blocks.append((start, end))
            start = end
        end += int(width)
    return [*blocks, (start, end)]


def emit(cx, model, constants):
    """Borrow field tiles and armature/simple column tiles; append no DMA."""
    if model.opt.enableflags & EnableBit.SLEEP or any(model.actuator_armature):
        raise NotImplementedError("crb: SLEEP and actuator_armature are unsupported")
    composite = cx.fields['crb']
    cx.issue('copy', composite, cx.fields['cinert'])
    for level in conv.for_levels_up(model):
        children = level[model.body_parentid[level] > 0]
        if len(children):
            values = conv.gather_static(cx, composite, children)
            conv.scatter_add_static(cx, composite, model.body_parentid[children], values)
            cx.release(values)
    if not model.nv:
        return
    rows, cols, diag, simple, tendons = indices(model)
    mass, motion = cx.fields['M'], cx.fields['cdof']
    blocks = _blocks(cx, model)
    for start, end in blocks:
        _mass_block(cx, model, composite, motion, mass.rows(start, end - start), rows[start:end], cols[start:end])
    conv.scatter_add_static(cx, mass, diag, constants['armature'])
    if len(simple):
        conv.scatter_static(cx, mass, diag[simple], constants['simple'])
    for tendon in tendons:
        jac = cx.fields['ten_J'].rows(int(tendon), 1)
        column = cx.temp(model.nv, 1)
        for dof in range(model.nv):
            cx.issue('copy', column.rows(dof, 1), jac.cols(dof))
        for start, end in blocks:
            first = conv.gather_static(cx, column, rows[start:end])
            second = conv.gather_static(cx, column, cols[start:end])
            cx.issue('scale', first, first, float(model.tendon_armature[tendon]))
            cx.issue('mul', first, first, second)
            target = mass.rows(start, end - start)
            cx.issue('add', target, target, first)
            cx.release(first)
            cx.release(second)
        cx.release(column)


def _build(model, group):
    cx = conv.Context(group)
    simple, tendons = indices(model)[3:]
    cx.fields['cinert'] = cx.temp(model.nbody, 10)
    if model.nv:
        cx.fields['cdof'] = cx.temp(model.nv, 6)
        if len(tendons):
            cx.fields['ten_J'] = cx.temp(model.ntendon, model.nv)
    inputs = tuple(cx.fields)
    cx.fields['crb'] = cx.temp(model.nbody, 10)
    constants, values = {}, []
    if model.nv:
        cx.fields['M'] = cx.temp(model.nC, 1)
        for name, array in (('armature', model.dof_armature), ('simple', model.dof_M0[simple])):
            if len(array):
                tile = cx.temp(len(array), 1)
                constants[name] = tile
                values.append(np.broadcast_to(array.astype(np.float32)[:, None], cx.shapes[tile.slot]).copy())
    outputs = tuple(name for name in BINDING.writes if name in cx.fields)
    emit(cx, model, constants)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    constant_slots = tuple(tile.slot for tile in constants.values())
    output_slots = tuple(cx.fields[name].slot for name in outputs)
    output_shapes = tuple(shapes[slot][:3] if name == 'M' else shapes[slot]
                          for name, slot in zip(outputs, output_slots, strict=True))
    cx.instructions['DMA'] += len(inputs) + len(outputs) + len(values)

    @nki.jit
    def crb_kernel(cinert, cdof=None, ten_J=None):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        fields = (cinert, cdof, ten_J)
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=fields[index])
        for index, slot in enumerate(constant_slots):
            nisa.dma_copy(dst=slots[slot], src=conv.shared_constant(values[index]))
        conv.execute_ops(slots, ops)
        results = []
        for index, slot in enumerate(output_slots):
            result = nl.ndarray(output_shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot].reshape(output_shapes[index]))
            results.append(result)
        return tuple(results)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                       crb_kernel, shapes[:len(inputs)], input_names=inputs, output_names=outputs)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
