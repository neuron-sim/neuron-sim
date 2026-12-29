"""Static-pose broadphase. Omit broadphase_geom from cx.fields in a fusion."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.core.broadphase.static import BINDING, coefficients, tables


def _compare(cx, left, right):
    result = cx.temp(*left.shape)
    cx.ops.append(('broadphase_le', result.ref(), left.ref(), right.ref()))
    cx.instructions['Vector'] += 1
    return result


def execute_ops(slots, ops, lower=_conv.execute_ops):
    for instruction in ops:
        op, dst, left, right = instruction
        if op == 'broadphase_le':
            nisa.tensor_tensor(dst=_conv._view(slots, dst), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.less_equal, engine=nisa.vector_engine)
        else:
            lower(slots, (instruction,))


def _endpoints(cx, values, pairs, op):
    first, second = (_conv.gather_static(cx, values, ids) for ids in pairs.T)
    cx.issue(op, second, second, first)
    cx.release(first)
    return second


def _box(cx, pairs, center, extent, margin):
    gap = _endpoints(cx, center, pairs, 'sub')
    cx.issue('abs', gap, gap)
    span = _endpoints(cx, extent, pairs, 'add')
    for axis in range(3):
        cx.issue('add', span.cols(axis), span.cols(axis), margin)
    axes = _compare(cx, gap, span)
    mask = cx.temp(len(pairs), 1)
    cx.issue('min_cols', mask, axes)
    for tile in (axes, gap, span):
        cx.release(tile)
    return mask


def emit(cx, model, constants):
    """Borrow (local AABB, margin/limit, optional int32 IDs); lower with execute_ops."""
    pairs, plane, hfield, _, _ = tables(model)
    if not len(pairs):
        return
    local, bounds, *identifiers = constants
    position, matrix = (cx.fields[name] for name in BINDING.reads)
    if not plane.all():
        center = _math.emit_mat_vec(cx, matrix, local.cols(0, 3))
        cx.issue('add', center, center, position)
        absolute = cx.binary('abs', matrix)
        extent = _math.emit_mat_vec(cx, absolute, local.cols(3, 3))
        cx.release(absolute)
    if plane.any():
        normal = cx.temp(model.ngeom, 3)
        for axis in range(3):
            cx.issue('copy', normal.cols(axis), matrix.cols(3 * axis + 2))
    for family in make_contact_layout(model).families:
        for start in range(family.pairs.start, family.pairs.stop, 128):
            count = min(128, family.pairs.stop - start)
            batch = pairs[start:start + count]
            params = bounds.rows(start, count)
            if not plane[start]:
                mask = _box(cx, batch, center, extent, params.cols(0))
            if not hfield[start]:
                delta = _endpoints(cx, position, batch, 'sub')
                direction = _conv.gather_static(cx, normal, batch[:, 0]) if plane[start] else delta
                measure = _math.emit_dot3(cx, delta, direction)
                test = _compare(cx, measure, params.cols(1))
                cx.release(measure)
                cx.release(delta)
                if plane[start]:
                    cx.release(direction)
                    mask = test
                else:
                    cx.issue('mul', mask, mask, test)
                    cx.release(test)
            cx.issue('copy', cx.fields['pair_hit'].rows(start, count), mask)
            if 'broadphase_geom' in cx.fields:
                geom = cx.fields['broadphase_geom'].rows(start, count)
                cx.issue('fill', geom, geom, -1)
                for side in range(2):
                    cx.issue('copy_if', geom.cols(side), identifiers[0].rows(start, count).cols(side), mask)
            cx.release(mask)
    if plane.any():
        cx.release(normal)
    if not plane.all():
        cx.release(center)
        cx.release(extent)


def _build(model, group):
    cx = _conv.Context(group)
    model = model.cast(np.float32)
    count = len(tables(model)[0])
    if not count:
        @nki.jit
        def empty(anchor):
            return anchor

        return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, 0,
                            empty, ((128, group, model.nbody, 4),), input_names=('xquat',), output_names=('xquat',))

    for name, rows, width, dtype in zip((*BINDING.reads, *BINDING.writes), (model.ngeom, model.ngeom, count, count),
                                        (3, 9, 1, 2), (nl.float32, nl.float32, nl.int32, nl.int32), strict=True):
        cx.fields[name] = cx.temp(rows, width, dtype)
    arrays = coefficients(model)
    constants = tuple(cx.temp(*array.shape, dtype) for array, dtype in
                      zip(arrays, (nl.float32, nl.float32, nl.int32), strict=True))
    values = tuple(np.broadcast_to(array, cx.shapes[tile.slot]).copy() for array, tile in
                   zip(arrays, constants, strict=True))
    emit(cx, model, constants)
    bound = cx.slot_bytes
    if bound > _conv.CAPACITY:
        raise _conv.CapacityError(f'{bound} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += 7

    @nki.jit
    def kernel(position, matrix):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        nisa.dma_copy(dst=slots[0], src=position)
        nisa.dma_copy(dst=slots[1], src=matrix)
        for index in range(3):
            nisa.dma_copy(dst=slots[4 + index], src=_conv.shared_constant(values[index]))
        execute_ops(slots, ops)
        hit = nl.ndarray(shapes[2], nl.int32, buffer=nl.shared_hbm)
        geom = nl.ndarray(shapes[3], nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=hit, src=slots[2])
        nisa.dma_copy(dst=geom, src=slots[3])
        return hit, geom

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, bound,
                        kernel, shapes[:2])


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
