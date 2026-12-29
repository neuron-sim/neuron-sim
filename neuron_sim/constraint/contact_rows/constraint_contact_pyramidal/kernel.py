"""Pyramidal contact rows. Inline with emit and lower with execute_ops."""

import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.constraint.core import efc_jac as _efc_jac
from neuron_sim.constraint.contact_rows.constraint_contact_frictionless.kernel import contact_kernel, empty_kernel
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal.static import BINDING, tables


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == 'coeff':
            nisa.dma_copy(dst=slots[dest], src=_conv.shared_constant(left))
        elif op == 'repeat_rows':
            nisa.tensor_copy(dst=_efc_jac._view(slots, dest), src=_efc_jac._view(slots, left),
                             engine=nisa.vector_engine)
        elif op == 'expand':
            _convex.execute_ops(slots, ((op, dest, left, right),))
        else:
            _efc_jac.execute_ops(slots, ((op, dest, left, right),))


def _repeat(cx, target, value, edges):
    count, width = value.shape
    for lane in range(cx.G):
        views = []
        for tile, stride in ((target, width), (value, 0)):
            _, group, rows, cols = cx.shapes[tile.slot]
            pitch = rows * cols
            views.append((tile.slot, lane * pitch + tile.first * cols + tile.col,
                          ((group * pitch, 128), (edges * cols if stride else cols, count),
                           (stride, edges), (1, width))))
        cx.ops.append(('repeat_rows', *views, None))
        cx.instructions['Vector'] += 1


def _metadata(cx, candidates, geoms, weights, selector):
    values = np.stack((geoms[:, 0], weights), axis=1).astype(np.float32)
    if selector is None:
        result = cx.temp(len(values), 2)
        cx.ops.append(('coeff', result.slot, np.broadcast_to(values, cx.shapes[result.slot]).copy(), None))
        cx.instructions['DMA'] += 1
        return result
    table = np.zeros((int(candidates[-1]) + 1, 2), np.float32)
    table[candidates] = values
    blocks = _efc_jac._tables(cx, table)
    result = cx.temp(selector.shape[0], 2)
    selected = cx.temp(2, 1)
    for index in range(selector.shape[0]):
        _efc_jac._lookup(cx, selector.rows(index, 1), blocks, selected)
        for col in range(2):
            cx.issue('copy', result.rows(index, 1).cols(col), selected.rows(col, 1))
    cx.release(selected)
    for *_, block in blocks:
        cx.release(block)
    return result


def _rows(cx, model, start, count, row, edges, meta):
    work = _convex._Work(cx)

    def contact(name):
        return cx.fields['contact_' + name].rows(start, count)

    def output(name):
        return cx.fields['efc_' + name].rows(row, count * edges)

    dist, margin = contact('dist'), contact('includemargin')
    pos = work.op('sub', dist, margin)
    valid = work.op('ge', work.op('copy', contact('cand')), 0.)
    active = work.op('mul', valid, work.op('lt', pos, 0.))
    mu = contact('friction').cols(0)
    square = work.op('mul', mu, mu)
    weight = meta.cols(1)
    total = work.op('add', weight, work.op('mul', square, weight))
    inv = work.op('scale', work.op('mul', total, work.op('scale', square, 2.)), 1. / float(model.opt.impratio))
    _repeat(cx, output('active'), active, edges)
    loss = output('frictionloss')
    cx.issue('fill', loss, loss, 0.)
    for name, value in (('pos', dist), ('margin', margin), ('pos_imp', pos), ('invweight', inv),
                        ('solref', contact('solref')), ('solimp', contact('solimp'))):
        _repeat(cx, output(name), work.choose(active, value, 0.), edges)
    work.keep(active)
    first = work.op('copy', contact('geom').cols(0))
    same = work.equal(first, meta.cols(0))
    sign = work.op('offset', work.op('scale', same, 2.), -1.)
    signed = work.op('mul', contact('frame'), sign)
    work.keep(active, signed)
    return active, signed


def _jacobian(cx, model, start, count, row, dim, pairs, selector, active, frame):
    nv = model.nv
    points = cx.fields['contact_pos'].rows(start, count)
    linear, angular = _efc_jac.emit_pair(cx, model, cx.fields['cdof'], cx.fields['subtree_com'], points,
                                        pairs, contact_cand=selector)
    edges = 2 * (dim - 1)
    friction = cx.fields['contact_friction'].rows(start, count)
    target = cx.fields['efc_J']

    def multiply(dest, vector, scalar):
        _efc_jac._pair_op(cx, 'jac_mul', dest, vector, scalar, None, 'dof', count, nv)

    def project(axis):
        jac = linear if axis < 3 else angular
        result, term = cx.temp(count * nv, 1), cx.temp(count * nv, 1)
        for col in range(3):
            multiply(term if col else result, jac.cols(col), frame.cols(3 * (axis % 3) + col))
            if col:
                cx.issue('add', result, result, term)
        cx.release(term)
        return result

    def edge_view(tile, first, step):
        _, group, rows, width = cx.shapes[tile.slot]
        pitch = rows * width
        return (tile.slot, (tile.first + first) * width,
                ((group * pitch, 128), (pitch, group), (step * nv, count), (1, nv)))

    if dim == 3:
        cx.release(angular)
    mask = cx.temp(count * nv, 1)
    _repeat(cx, mask, active, nv)
    normal = project(0)
    for axis in range(1, dim):
        tangent = project(axis)
        multiply(tangent, tangent, friction.cols(axis - 1))
        for side, op in enumerate(('add', 'sub')):
            raw = cx.binary(op, normal, tangent)
            value = cx.select(mask, raw, 0.)
            cx.release(raw)
            offset = row + 2 * (axis - 1) + side
            cx.ops.append(('repeat_rows', edge_view(target, offset, edges), edge_view(value, 0, 1), None))
            cx.instructions['Vector'] += 1
            cx.release(value)
        cx.release(tangent)
    if dim > 3:
        cx.release(angular)
    for tile in (mask, normal, linear):
        cx.release(tile)


def emit(cx, model, constants=None, *, row_base=0):
    """Borrow full contact and constraint fields; row_base offsets family-local outputs."""
    _emit_blocks(cx, model, row_base, 32)


def _emit_blocks(cx, model, row_base, limit):
    layout = make_contact_layout(model)
    largest = 0
    for dim, slots, candidates, rows, geoms, bodies, weights in tables(model):
        fixed = dim in layout.uncapped_candidates
        if not fixed:
            pairs = np.zeros((int(candidates[-1]) + 1, 2), np.int32)
            pairs[candidates] = bodies
        room = (_conv.CAPACITY - cx.live) // (4 * cx.G) - 3 * model.nv
        scratch = (8 if dim == 3 else 10) * model.nv + 10
        block = max(1, min(limit, room // max(scratch, 48)))
        largest = max(largest, min(block, len(slots)))
        for base in range(0, len(slots), block):
            count = min(block, len(slots) - base)
            part = slice(base, base + count) if fixed else slice(None)
            start, row = int(slots[base]), int(rows[base, 0]) - row_base
            selector = None if fixed else cx.fields['contact_cand'].rows(start, count)
            meta = _metadata(cx, candidates, geoms[part], weights[part], selector)
            active, frame = _rows(cx, model, start, count, row, rows.shape[1], meta)
            cx.release(meta)
            if model.nv:
                _jacobian(cx, model, start, count, row, int(dim), bodies[part] if fixed else pairs,
                          selector, active, frame)
            cx.release(active)
            cx.release(frame)
    return largest


def _physical_bytes(cx):
    """Lookup's nc_transpose lowers to a shared float32 identity in addition to the explicit slots."""
    identity = nl.tile_size.pmax * np.dtype(np.float32).itemsize if any(op[0] == 'lookup' for op in cx.ops) else 0
    return cx.slot_bytes + identity


def _build(model, group, limit=32):
    cx = _conv.Context(group)
    groups = tables(model)
    start = int(groups[0][3][0, 0]) if groups else 0
    rows = sum(entry[3].size for entry in groups)
    if not rows:
        return empty_kernel(model, BINDING, cx)
    count = make_contact_layout(model).ncon_max
    sizes = [(count, width) for width in (1, 3, 9, 2, 1, 1, 5, 2, 5)] + [(model.nv, 6), (model.nbody, 3)]
    for name, shape in zip(BINDING.reads[:len(sizes)], sizes, strict=True):
        if shape[0]:
            dtype = nl.int32 if name in ('contact_cand', 'contact_geom') else nl.float32
            cx.fields[name] = cx.temp(*shape, dtype=dtype)
    inputs = tuple(cx.fields)
    for name, width in zip(BINDING.writes, (model.nv, 1, 1, 1, 1, 1, 1, 2, 5), strict=True):
        if width:
            cx.fields[name] = cx.temp(rows, width, dtype=nl.int32 if name == 'efc_active' else nl.float32)
    outputs = tuple(name for name in BINDING.writes if name in cx.fields)
    largest = _emit_blocks(cx, model, start, limit)
    bound = _physical_bytes(cx)
    if bound > _conv.CAPACITY:
        if largest > 1:
            return _build(model, group, largest // 2)
        raise _conv.CapacityError(f'{bound} bytes/partition exceeds {_conv.CAPACITY}')
    cx.instructions['DMA'] += len(inputs) + len(outputs)
    return contact_kernel(model, BINDING, cx, inputs, outputs, start, rows, bound, execute_ops)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    try:
        return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))
    except _conv.CapacityError as error:
        raise _conv.CapacityError(f'nv={m.nv} nbody={m.nbody} G={G}: {error}') from error


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
