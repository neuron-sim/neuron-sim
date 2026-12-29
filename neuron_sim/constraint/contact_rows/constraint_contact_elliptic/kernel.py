"""Resident elliptic rows, with one independent frame direction per row."""

import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.constraint.core import efc_jac as _efc_jac
from neuron_sim.constraint.contact_rows.constraint_contact_frictionless.kernel import contact_kernel, empty_kernel
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.constraint.contact_rows.constraint_contact_elliptic.static import BINDING, candidate_table, groups


def _expand(cx, column, width):
    result = cx.temp(column.shape[0], width)
    cx.ops.append(('expand', result.ref(), column.ref(), width))
    cx.instructions['Vector'] += 1
    return result


def _store(cx, dest, source, stride, span=1):
    count = source.shape[0] // span
    width = source.shape[1]
    pitch = cx.shapes[dest.slot][2] * dest.shape[1]
    pattern = ((cx.G * pitch, 128), (pitch, cx.G), (stride * span * width, count), (1, span * width))
    cx.ops.append(('store', (dest.slot, dest.first * dest.shape[1], pattern), source.ref(), (count, span * width)))
    cx.instructions['Vector'] += 1


def _equal(cx, left, right):
    result = cx.temp(*left.shape)
    cx.ops.append(('equal', result.ref(), left.ref(), right.ref()))
    cx.instructions['Vector'] += 1
    return result


def _metadata(cx, group, cand, fixed, ncand):
    count = cand.shape[0]
    table = candidate_table(group)
    result = cx.temp(count, 4)
    if fixed:
        values = np.broadcast_to(table, cx.shapes[result.slot]).copy()
        cx.ops.append(('metadata', result.slot, values, None))
        cx.instructions['DMA'] += 1
    else:
        full = np.zeros((ncand, 4), np.float32)
        full[group.candidates] = table
        blocks = _efc_jac._tables(cx, full)
        for index in range(count):
            selected = cx.temp(4, 1)
            _efc_jac._lookup(cx, cand.rows(index, 1), blocks, selected)
            _store(cx, result.rows(index, 1), selected, 1, 4)
            cx.release(selected)
        for _, _, _, tile in blocks:
            cx.release(tile)
    return result


def _parameters(cx, fields, dim, row, active, weight, impratio):
    count = active.shape[0]
    dist, margin = fields['contact_dist'], fields['contact_includemargin']
    gap = cx.binary('sub', dist, margin)
    override = fields['contact_solreffriction']
    magnitude = cx.binary('abs', override)
    total = cx.temp(count, 1)
    cx.issue('sum_cols', total, magnitude)
    cx.release(magnitude)
    fallback = cx.binary('le', total, 0.)
    cx.release(total)
    choose = _expand(cx, fallback, 2)
    cx.release(fallback)
    ref = fields['contact_solref']
    tangent_ref = cx.select(choose, ref, override)
    cx.release(choose)
    mask = _expand(cx, active, dim - 1)
    friction = cx.select(mask, fields['contact_friction'].cols(0, dim - 1), 1.)
    cx.release(mask)
    ratio = emit_recip(cx, friction)
    first = _expand(cx, friction.cols(0), dim - 1)
    cx.release(friction)
    cx.issue('mul', ratio, ratio, first)
    cx.release(first)
    cx.issue('mul', ratio, ratio, ratio)
    scale = _expand(cx, weight, dim - 1)
    cx.issue('scale', scale, scale, 1. / max(float(impratio), 1e-15))
    cx.issue('mul', ratio, ratio, scale)
    cx.release(scale)

    def write(name, value, directions):
        width = value.shape[1]
        predicate = active if width == 1 else _expand(cx, active, width)
        masked = cx.select(predicate, value, 0.)
        if width != 1:
            cx.release(predicate)
        for direction in directions:
            _store(cx, cx.fields[name].rows(row + direction, 1), masked, dim)
        cx.release(masked)

    for name in ('efc_pos', 'efc_margin', 'efc_frictionloss'):
        target = cx.fields[name].rows(row, count * dim)
        cx.issue('fill', target, target, 0.)
    write('efc_pos', dist, (0,))
    write('efc_margin', margin, (0,))
    write('efc_pos_imp', gap, range(dim))
    write('efc_solimp', fields['contact_solimp'], range(dim))
    write('efc_solref', ref, (0,))
    write('efc_solref', tangent_ref, range(1, dim))
    write('efc_invweight', weight, (0,))
    for direction in range(dim):
        _store(cx, cx.fields['efc_active'].rows(row + direction, 1), active, dim)
        if direction:
            write('efc_invweight', ratio.cols(direction - 1), (direction,))
    for tile in (gap, tangent_ref, ratio):
        cx.release(tile)


def _project(cx, model, fields, dim, row, pairs, fixed, sign, active):
    nv = model.nv
    count = active.shape[0]
    for start in range(0, count, 8):
        size = min(8, count - start)
        linear, angular = _efc_jac.emit_pair(
            cx, model, cx.fields['cdof'], cx.fields['subtree_com'], fields['contact_pos'].rows(start, size),
            pairs[start:start + size] if fixed else pairs,
            contact_cand=None if fixed else fields['contact_cand'].rows(start, size))
        frame = fields['contact_frame'].rows(start, size)
        products = cx.temp(size * nv, 3)
        dot = cx.temp(size * nv, 1)
        predicate = _expand(cx, active.rows(start, size), nv)
        for direction in range(dim):
            axis = frame.cols(3 * (direction % 3), 3)
            jac = linear if direction < 3 else angular
            _efc_jac._pair_op(cx, 'jac_mul', products, jac, axis, None, 'dof', size, nv)
            cx.issue('sum_cols', dot, products)
            _efc_jac._pair_op(cx, 'jac_mul', dot, dot, sign.rows(start, size), None, 'dof', size, nv)
            target = cx.fields['efc_J'].rows((row + start * dim + direction) * nv, nv)
            masked = cx.temp(size * nv, 1)
            cx.ops.append(('mask_jac', masked.ref(), dot.ref(), predicate.ref()))
            cx.instructions['Vector'] += 2
            _store(cx, target, masked, dim, nv)
            cx.release(masked)
        for tile in (linear, angular, products, dot, predicate):
            cx.release(tile)


def emit(cx, model, constants=None, *, finish_parameters=None):
    """Read full contact fields; write contiguous family-local rows, J flattened by dof."""
    model = model.cast(np.float32)
    layout = make_contact_layout(model)
    family = groups(model)
    projections = []
    for group in family:
        dim = int(group.dim)
        start, count = int(group.slots.start), int(group.slots.stop - group.slots.start)
        row = int(group.rows.start - family[0].rows.start)
        fields = {name: cx.fields[name].rows(start, count) for name in BINDING.reads if name.startswith('contact_')}
        fixed = dim in layout.uncapped_candidates
        if fixed and not np.array_equal(layout.uncapped_candidates[dim], group.candidates):
            raise ValueError('contact slot order differs from elliptic candidate order')
        cand = fields['contact_cand']
        metadata = _metadata(cx, group, cand, fixed, layout.ncand)
        valid = _equal(cx, cand, metadata.cols(0))
        active = cx.binary('greater', fields['contact_includemargin'], fields['contact_dist'])
        cx.issue('mul', active, active, valid)
        cx.issue('mul', active, active, metadata.cols(2))
        cx.release(valid)
        sign = _equal(cx, fields['contact_geom'].cols(0), metadata.cols(1))
        cx.issue('scale', sign, sign, 2.)
        cx.issue('offset', sign, sign, -1.)
        _parameters(cx, fields, dim, row, active, metadata.cols(3), model.opt.impratio)
        cx.release(metadata)
        if model.nv:
            pairs = group.bodies
            if not fixed:
                pairs = np.zeros((layout.ncand, 2), np.int32)
                pairs[group.candidates] = group.bodies
            projections.append((fields, dim, row, pairs, fixed, sign, active))
        else:
            cx.release(sign)
            cx.release(active)
    if finish_parameters is not None:
        finish_parameters()
    for fields, dim, row, pairs, fixed, sign, active in projections:
        _project(cx, model, fields, dim, row, pairs, fixed, sign, active)
        cx.release(sign)
        cx.release(active)


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == 'metadata':
            nisa.dma_copy(dst=slots[dest], src=_conv.shared_constant(left))
        elif op == 'equal':
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.equal, engine=nisa.vector_engine)
        elif op == 'expand':
            nisa.tensor_copy(dst=_conv._view(slots, dest), src=_conv._view(slots, left).broadcast(3, right),
                             engine=nisa.vector_engine)
        elif op in ('store', 'dma_store'):
            source = _conv._view(slots, left)
            block = source.reshape((128, source.shape[1], *right))
            if op == 'dma_store':
                nisa.dma_copy(dst=_efc_jac._view(slots, dest), src=block)
            else:
                nisa.tensor_copy(dst=_efc_jac._view(slots, dest), src=block, engine=nisa.vector_engine)
        elif op == 'mask_jac':
            value = _conv._view(slots, dest)
            mask = _conv._view(slots, right).reshape(value.shape)
            nisa.memset(dst=value, value=0., engine=nisa.vector_engine)
            nisa.tensor_copy_predicated(dst=value, src=_conv._view(slots, left), predicate=mask.view(nl.uint32))
        else:
            _efc_jac.execute_ops(slots, ((op, dest, left, right),))


def _physical_layout(cx, jac, parameter_slots):
    """Count every slot plus the shared float32 identity used by lookup's nc_transpose.

    Only a dedicated J slot can move to HBM: earlier slots may still be used by parameter ops.
    """
    identity = 128 * np.dtype(np.float32).itemsize if cx.instructions['Tensor'] else 0
    bound = cx.slot_bytes + identity
    stream = bound > _conv.CAPACITY and jac is not None and jac >= parameter_slots
    if stream:
        bound -= 4 * cx.G * cx.shapes[jac][2]
        cx.instructions['DMA'] -= 1
        for index, (op, dest, left, right) in enumerate(cx.ops):
            if op == 'store' and dest[0] == jac:
                cx.ops[index] = ('dma_store', dest, left, right)
                cx.instructions['Vector'] -= 1
                cx.instructions['DMA'] += 1
    if bound > _conv.CAPACITY:
        raise _conv.CapacityError(f'{bound} bytes/partition exceeds {_conv.CAPACITY}')
    return bound, stream


def _build(model, group):
    cx = _conv.Context(group)
    family = groups(model)
    start = int(family[0].rows.start) if family else 0
    rows = int(family[-1].rows.stop) - start if family else 0
    if not rows:
        return empty_kernel(model, BINDING, cx)
    count = make_contact_layout(model).ncon_max
    sizes = [(count, width) for width in (1, 3, 9, 1, 2, 1, 5, 2, 2, 5)] + [(model.nv, 6), (model.nbody, 3)]
    integers = ('contact_geom', 'contact_cand')
    for name, size in zip(BINDING.reads, sizes, strict=True):
        if size[0]:
            cx.fields[name] = cx.temp(*size, dtype=nl.int32 if name in integers else nl.float32)
    inputs = tuple(cx.fields)
    for name, width in zip(BINDING.writes[1:], (1, 1, 1, 1, 1, 1, 2, 5), strict=True):
        cx.fields[name] = cx.temp(rows, width, dtype=nl.int32 if name == 'efc_active' else nl.float32)
    parameters = BINDING.writes[1:]
    parameter_ops = []
    parameter_slots = 0

    def finish_parameters():
        nonlocal parameter_slots
        parameter_slots = len(cx.shapes)
        parameter_ops.extend(cx.ops)
        cx.ops.clear()
        for name, tile in cx.fields.items():
            if name not in ('contact_cand', 'contact_pos', 'contact_frame', 'cdof', 'subtree_com'):
                cx.release(tile)
        if model.nv:
            cx.fields['efc_J'] = cx.temp(rows * model.nv, 1)

    emit(cx, model, finish_parameters=finish_parameters)
    jac = cx.fields['efc_J'].slot if 'efc_J' in cx.fields else None
    outputs = ('efc_J', *parameters) if jac is not None else parameters
    cx.instructions['DMA'] += len(inputs) + len(outputs)
    bound, stream = _physical_layout(cx, jac, parameter_slots)
    return contact_kernel(model, BINDING, cx, inputs, outputs, start, rows, bound, execute_ops,
                          parameter_ops=tuple(parameter_ops), stream=stream)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    try:
        return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))
    except _conv.CapacityError as error:
        raise _conv.CapacityError(f'nv={m.nv} ncon={make_contact_layout(m).ncon_max} G={G}: {error}') from error


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
