"""Resident point Jacobians, not a constraint stage. Lower with execute_ops.

Tiles have prefix [128,G]; cdof, com and points have tails [nv,6],
[nbody,3] and [K,3]. A static call returns two owned [K*nv,3] tiles.
Pass consume(cx, point_index, jacp, jacr) to any emitter to project or
accumulate directly into the caller's efc_J. The callback borrows two
[nv,3] tiles for that point only; no K-point result is allocated.
"""

from itertools import groupby

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.support.static import body_dof_mask
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="efc_jac",
    summary="Point Jacobians of bodies and body pairs for constraint rows.",
    reference=(),
    kernel=("build", "BINDING", "emit_jac", "emit_pair", "emit_contact", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_efc_jac', ('cdof', 'subtree_com', 'points'), ('jacp', 'jacr'))


def _each(cx, points, nv, calculate, consume):
    count = points.shape[0]
    output = None if consume is not None else tuple(cx.temp(count * nv, 3) for _ in range(2))
    for index in range(count):
        pos, rot = calculate(index, points.rows(index, 1))
        if consume is None:
            for dest, src in zip(output, (pos, rot), strict=True):
                cx.issue('copy', dest.rows(index * nv, nv), src)
        else:
            consume(cx, index, pos, rot)
        cx.release(pos)
        cx.release(rot)
    return output


def emit_jac(cx, model, cdof, com, points, bodies, *, consume=None):
    """Static single-body route. World has an empty ancestor mask."""
    if len(bodies) != points.shape[0]:
        raise ValueError('one static body per point required')
    masks = body_dof_mask(model)

    def batch(local_points, local_bodies):
        pos = _math.emit_site_jac(cx, model, cdof, com, local_points, local_bodies)
        rot = cx.temp(len(local_bodies) * model.nv, 3)
        cx.issue('fill', rot, rot, 0.)
        for index, body in enumerate(local_bodies):
            for start, length in _runs(masks[body]):
                if masks[body, start]:
                    cx.issue('copy', rot.rows(index*model.nv + start, length), cdof.rows(start, length).cols(0, 3))
        return pos, rot

    if consume is None:
        return batch(points, bodies)
    return _each(cx, points, model.nv, lambda index, point: batch(point, (bodies[index],)), consume)


def _runs(values):
    start = 0
    for _, entries in groupby(values):
        length = sum(1 for _ in entries)
        yield start, length
        start += length


def _pattern(cx, tile, count, nv, repeat, components, lane):
    _, group, rows, width = cx.shapes[tile.slot]
    pitch = rows * width
    step = width if repeat == 'dof' else nv * width
    return (tile.slot, lane * pitch + tile.first * width + tile.col,
            ((group*pitch, 128), (0 if repeat == 'point' else step, count),
             (0 if repeat == 'dof' else width, nv), (0 if repeat == 'xyz' else 1, components)))


def _pair_op(cx, op, dest, left, right, repeat_left, repeat_right, count, nv):
    for lane in range(cx.G):
        views = tuple(_pattern(cx, tile, count, nv, repeat, dest.shape[1], lane) for tile, repeat in
                      ((dest, None), (left, repeat_left), (right, repeat_right)))
        cx.ops.append((op, *views))
        cx.instructions['Vector'] += 1


def _pair_geometry(cx, count, nv, cdof, roots, points, mask):
    offset = cx.temp(count * nv, 3)
    _pair_op(cx, 'jac_sub', offset, points, roots, 'dof', 'point', count, nv)
    pos = cx.temp(count * nv, 3)
    term = cx.temp(count * nv, 1)
    for axis in range(3):
        head, tail = (axis+1) % 3, (axis+2) % 3
        target = pos.cols(axis)
        _pair_op(cx, 'jac_mul', target, cdof.cols(head), offset.cols(tail), 'point', None, count, nv)
        _pair_op(cx, 'jac_mul', term, cdof.cols(tail), offset.cols(head), 'point', None, count, nv)
        cx.issue('sub', target, target, term)
    cx.release(term)
    cx.release(offset)
    _pair_op(cx, 'jac_add', pos, pos, cdof.cols(3, 3), None, 'point', count, nv)
    _pair_op(cx, 'jac_mul', pos, pos, mask, None, 'xyz', count, nv)
    rot = cx.temp(count * nv, 3)
    _pair_op(cx, 'jac_mul', rot, cdof.cols(0, 3), mask, 'point', 'xyz', count, nv)
    return pos, rot


def _tables(cx, table):
    blocks = []
    for base in range(0, len(table), 128):
        for col in range(0, table.shape[1], 512):
            part = np.ascontiguousarray(table[base:base+128, col:col+512])
            tile = cx.temp(1, part.shape[1])
            cx.ops.append(('table', tile.slot, part.shape[0], part))
            cx.instructions['DMA'] += 1
            blocks.append((base, col, part.shape, tile))
    return blocks


def _lookup(cx, cand, blocks, mask):
    cx.issue('fill', mask, mask, 0.)
    ordinal = cx.binary('copy', cand)
    for base, col, (height, width), table in blocks:
        ids = cx.temp(1, height)
        hot, trans, product = cx.temp(1, height), cx.temp(1, 128), cx.temp(width, 1)
        cx.ops.append(('onehot', (ids.slot, hot.slot), ordinal.ref(), base))
        cx.ops.append(('lookup', product.slot, (hot.slot, trans.slot, height), table.slot))
        cx.instructions['Vector'] += 1 + 3 * cx.G
        cx.instructions['Tensor'] += 2 * cx.G
        target = mask.rows(col, width)
        cx.issue('add', target, target, product)
        for tile in (ids, hot, trans, product):
            cx.release(tile)
    cx.release(ordinal)


def emit_pair(cx, model, cdof, com, points, pairs, *, contact_cand=None, consume=None):
    """J(second)-J(first) at one common point; (0, body) selects one side.

    pairs indexes points for static use, or candidates for runtime int32
    contact_cand[K,1]. Invalid candidate ids select an all-zero row. Any
    nonzero signed mask refers to a body in the dof's own tree, so using
    the dof's root COM is valid even for a pair spanning different trees.
    For distinct anchors use emit_jac at each anchor and subtract.
    """
    count = points.shape[0]
    if (contact_cand is None and len(pairs) != count or
            contact_cand is not None and contact_cand.shape != (count, 1)):
        raise ValueError('point and selector counts differ')
    masks = body_dof_mask(model).astype(np.float32)
    pairs = np.asarray(pairs, dtype=np.int32).reshape(-1, 2)
    table = masks[pairs[:, 1]] - masks[pairs[:, 0]]
    blocks = [] if contact_cand is None else _tables(cx, table)
    roots = _conv.gather_static(cx, com, model.body_rootid[model.dof_bodyid])

    def select(index, mask):
        if contact_cand is None:
            for start, length in _runs(table[index]):
                view = mask.rows(start, length)
                cx.issue('fill', view, view, float(table[index, start]))
        else:
            _lookup(cx, contact_cand.rows(index, 1), blocks, mask)

    def calculate(index, point):
        mask = cx.temp(model.nv, 1)
        select(index, mask)
        result = _pair_geometry(cx, 1, model.nv, cdof, roots, point, mask)
        cx.release(mask)
        return result

    if consume is None and count and model.nv:
        mask = cx.temp(count * model.nv, 1)
        for index in range(count):
            select(index, mask.rows(index * model.nv, model.nv))
        result = _pair_geometry(cx, count, model.nv, cdof, roots, points, mask)
        cx.release(mask)
    else:
        result = _each(cx, points, model.nv, calculate, consume)
    cx.release(roots)
    for _, _, _, tile in blocks:
        cx.release(tile)
    return result


def emit_contact(cx, model, cdof, com, points, contact_cand, *, consume=None):
    """Route each condim group according to its build-time slot capacity."""
    layout = make_contact_layout(model)
    if points.shape[0] != layout.ncon_max:
        raise ValueError('expected one point per contact slot')
    pairs = np.empty((layout.ncand, 2), np.int32)
    dims = np.empty(layout.ncand, np.int32)
    for entries in layout.candidates.values():
        for pair, start, width in entries:
            pairs[start:start+width] = model.geom_bodyid[layout.pair_geom[pair]]
            dims[start:start+width] = layout.pair_dim[pair]
    outputs = None if consume is not None else tuple(cx.temp(layout.ncon_max * model.nv, 3) for _ in range(2))
    for start, length in _runs(layout.contact_dim):
        candidates = pairs[dims == layout.contact_dim[start]]
        def use(context, local, pos, rot, start=start):
            if consume is not None:
                consume(context, start + local, pos, rot)
            else:
                for dest, src in zip(outputs, (pos, rot), strict=True):
                    context.issue('copy', dest.rows((start + local) * model.nv, model.nv), src)
        fixed = len(candidates) == length
        emit_pair(cx, model, cdof, com, points.rows(start, length), candidates if fixed else pairs,
                  contact_cand=None if fixed else contact_cand.rows(start, length), consume=use)
    return outputs


def _view(slots, pattern):
    slot, offset, strides = pattern
    return slots[slot].ap(pattern=strides, offset=offset)


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op in ('jac_sub', 'jac_add', 'jac_mul'):
            operation = nl.subtract if op == 'jac_sub' else nl.add if op == 'jac_add' else nl.multiply
            nisa.tensor_tensor(dst=_view(slots, dest), data1=_view(slots, left), data2=_view(slots, right),
                               op=operation, engine=nisa.vector_engine)
        elif op == 'table':
            nisa.dma_copy(dst=slots[dest][:left, 0, 0, :], src=_conv.shared_constant(right))
        elif op == 'onehot':
            ids, hot = dest
            nisa.iota(dst=slots[ids][:, 0, 0, :], pattern=[[1, slots[ids].shape[-1]]],
                      offset=right, channel_multiplier=0)
            for group in range(slots[hot].shape[1]):
                index = slots[left[0]][:, group, left[1], left[3]:left[4]]
                nisa.tensor_scalar(dst=slots[hot][:, group, 0, :], data=slots[ids][:, 0, 0, :],
                                   operand0=index, op0=nl.equal, engine=nisa.vector_engine)
        elif op == 'lookup':
            hot, scratch, height = left
            for group in range(slots[dest].shape[1]):
                trans = nl.ndarray((height, 128), nl.float32, buffer=nl.psum)
                nisa.nc_transpose(dst=trans, data=slots[hot][:, group, 0, :])
                nisa.tensor_copy(dst=slots[scratch][:height, group, 0, :], src=trans, engine=nisa.vector_engine)
                result = nl.ndarray((128, slots[dest].shape[2]), nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=result, stationary=slots[scratch][:height, group, 0, :],
                               moving=slots[right][:height, 0, 0, :], accumulate=False)
                nisa.tensor_copy(dst=slots[dest][:, group, :, 0], src=result, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _wrapper(model, group, sizes, emit, binding=BINDING):
    cx = _conv.Context(group)
    sources = [cx.temp(*size) for size in sizes]
    outputs = emit(cx, *sources)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    dests = tuple(tile.slot for tile in outputs)
    cx.instructions['DMA'] += len(sources) + len(dests)

    def run(args):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(len(args)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, ops)
        results = []
        for dest in dests:
            target = nl.ndarray(shapes[dest], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[dest])
            results.append(target)
        return tuple(results)

    if len(sources) == 3:
        @nki.jit
        def kernel(cdof, com, points):
            return run((cdof, com, points))
    else:
        @nki.jit
        def kernel(cdof, com, points, candidate):
            return run((cdof, com, points, candidate))

    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    return _conv.Kernel(binding.segment, binding.reads, binding.writes, group, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(sources)], tuple(dtypes[:len(sources)]))


def build(m, G=1, *, bodies=None):
    """Standalone static measurement wrapper; fused kernels call the emitters."""
    bodies = (m.nbody - 1,) if bodies is None else tuple(bodies)
    def make():
        try:
            return _wrapper(m, G, [(m.nv, 6), (m.nbody, 3), (len(bodies), 3)],
                            lambda cx, *args: emit_jac(cx, m, *args, bodies))
        except _conv.CapacityError as error:
            raise _conv.CapacityError(f'nv={m.nv} nbody={m.nbody} K={len(bodies)} G={G}: {error}') from error
    return m.cache((__name__, G, bodies), make)
