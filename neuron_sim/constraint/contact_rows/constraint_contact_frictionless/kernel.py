"""Normal rows on family-local resident tiles. Lower with _efc_jac.execute_ops."""

from dataclasses import dataclass
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.constraint.core import efc_jac as _efc_jac
from neuron_sim.constraint.contact_rows.constraint_contact_frictionless.static import BINDING, tables

_INPUTS = BINDING.reads[:10]


def coefficients(model):
    _, slots, candidates, geom, _, weight, movable = tables(model)
    values = np.empty((len(candidates), 3), np.float32)
    values[:, 0], values[:, 1], values[:, 2] = geom, weight, movable
    if len(slots) == len(candidates):
        return values
    expanded = np.zeros((int(candidates.max()) + 1, 3), np.float32)
    expanded[candidates] = values
    return expanded


def emit(cx, model, constants=None):
    """Static slots use resident coefficients; capped slots load global candidate tables."""
    table = tables(model)
    if table is None:
        return
    if not model.nv:
        for name in BINDING.writes[1:]:
            target = cx.fields[name]
            cx.issue('fill', target, target, 0.)
        return
    rows, slots, candidates, _, pairs, _, _ = table
    count = len(rows)
    selected, geom, points, frame, dist, margin, ref, imp, cdof, com = (cx.fields[name] for name in _INPUTS)
    jac, flags, pos, depth, limit, loss, weight, solref, solimp = (cx.fields[name] for name in BINDING.writes)
    capped = count < len(candidates)
    if capped:
        values = coefficients(model)
        blocks = _efc_jac._tables(cx, values)
        constants = cx.temp(count, 3)
        lookup = cx.temp(3, 1)
        for index in range(count):
            _efc_jac._lookup(cx, selected.rows(index, 1), blocks, lookup)
            for col in range(3):
                cx.issue('copy', constants.rows(index, 1).cols(col), lookup.rows(col, 1))
        cx.release(lookup)
        for _, _, _, tile in blocks:
            cx.release(tile)
        expanded = np.zeros((len(values), 2), np.int32)
        expanded[candidates] = pairs
        pairs = expanded

    ordinal = cx.binary('copy', selected)
    active = cx.binary('ge', ordinal, 0.)
    cx.release(ordinal)
    cx.issue('mul', active, active, constants.cols(2))
    cx.issue('sub', depth, dist, margin)
    inside = cx.binary('lt', depth, 0.)
    cx.issue('mul', active, active, inside)
    cx.release(inside)
    cx.issue('copy', flags, active)
    cx.issue('fill', loss, loss, 0.)
    for target, source in ((pos, dist), (depth, depth), (limit, margin), (weight, constants.cols(1)),
                           (solref, ref), (solimp, imp)):
        for col in range(target.shape[1]):
            cx.issue('mul', target.cols(col), source.cols(col), active)

    sign = cx.binary('copy', geom.cols(0))
    cx.issue('sub', sign, sign, constants.cols(0))
    if capped:
        cx.release(constants)
    cx.issue('mul', sign, sign, sign)
    cx.issue('lt', sign, sign, 1.)
    cx.issue('scale', sign, sign, 2.)
    cx.issue('offset', sign, sign, -1.)
    cx.issue('mul', sign, sign, active)
    cx.release(active)

    def project(context, index, jacp, jacr):
        products = context.binary('mul_rows', jacp, frame.rows(index, 1).cols(0, 3))
        target = jac.rows(index * model.nv, model.nv)
        context.issue('sum_cols', target, products)
        context.release(products)
        context.issue('mul_rows', target, target, sign.rows(index, 1))

    _efc_jac.emit_pair(cx, model, cdof, com, points, pairs, contact_cand=selected if capped else None,
                       consume=project)
    cx.release(sign)


@dataclass
class _FamilyKernel(_conv.Kernel):
    rows: slice | None = None
    slots: slice | None = None
    compact: tuple = ()

    def batches(self, data):
        size = 128 * self.G
        for start in range(0, data.nenv, size):
            indices = np.arange(start, start + size)
            indices[indices >= data.nenv] = 0
            inputs = []
            shapes = self.compact or self.shapes
            fields = zip(self.input_names[:len(shapes)], shapes, self.dtypes[:len(shapes)], strict=True)
            for name, shape, dtype in fields:
                field = getattr(data, name)
                if self.slots is not None and name.startswith('contact_'):
                    source = field[indices, self.slots]
                else:
                    source = field[indices]
                inputs.append(np.ascontiguousarray(source, dtype).reshape(shape))
            yield tuple(inputs)

    def simulate(self, data):
        if data.dtype != np.float32:
            raise TypeError('kernel simulation requires float32 Data')
        if self.rows is None:
            for args in self.batches(data):
                self.simulate_batch(*args)
            return data
        result = {name: getattr(data, name).copy() for name in self.writes}
        size = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            outputs = self.simulate_batch(*args)
            start = batch * size
            for name, output in zip(self.output_names, outputs, strict=True):
                target = result[name][start:start + size, self.rows]
                target[:] = output.reshape(size, *target.shape[1:])[:len(target)]
        return data.replace(**result)


def empty_kernel(model, binding, cx):
    normal = binding is BINDING
    names = ('time',) if normal else ('subtree_com',)
    shape = (128, cx.G, 1) if normal else (128, cx.G, model.nbody, 3)
    cx.instructions['DMA'] = 2
    bound = 4 * prod(shape[1:])
    if bound > _conv.CAPACITY:
        raise _conv.CapacityError(f'{bound} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def identity(source):
        tile = nl.ndarray(shape, nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=tile, src=source)
        nisa.dma_copy(dst=source, src=tile)
        return source if normal else (source,)

    return _FamilyKernel(binding.segment, binding.reads, binding.writes, cx.G, cx.instructions, bound,
                         identity, (shape,), input_names=names, output_names=names)


def _build(model, group):
    cx = _conv.Context(group)
    table = tables(model)
    if table is None:
        return empty_kernel(model, BINDING, cx)
    rows, slots, candidates = table[:3]
    count = len(rows)
    inputs = _INPUTS if model.nv else ('contact_dist',)
    outputs = BINDING.writes if model.nv else BINDING.writes[1:]
    if model.nv:
        for name, width in zip(_INPUTS[:8], (1, 2, 3, 9, 1, 1, 2, 5), strict=True):
            cx.fields[name] = cx.temp(count, width, nl.int32 if name in _INPUTS[:2] else nl.float32)
        cx.fields['cdof'] = cx.temp(model.nv, 6)
        cx.fields['subtree_com'] = cx.temp(model.nbody, 3)
        cx.fields['efc_J'] = cx.temp(count * model.nv, 1)
    else:
        cx.fields['contact_dist'] = cx.temp(count, 1)
    for name, width in zip(BINDING.writes[1:], (1, 1, 1, 1, 1, 1, 2, 5), strict=True):
        cx.fields[name] = cx.temp(count, width, nl.int32 if name == 'efc_active' else nl.float32)
    constants = cx.temp(count, 3) if model.nv and count == len(candidates) else None
    emit(cx, model, constants)
    values = np.broadcast_to(coefficients(model), cx.shapes[constants.slot]).copy() if constants is not None else None
    cx.instructions['DMA'] += len(inputs) + len(outputs) + int(constants is not None)
    bound = cx.slot_bytes + (512 if cx.instructions['Tensor'] else 0)
    return contact_kernel(model, BINDING, cx, inputs, outputs, int(rows[0]), count, bound, _efc_jac.execute_ops,
                          contact_start=int(slots[0]), constants=constants, values=values)


def contact_kernel(model, binding, cx, inputs, outputs, start, count, bound, execute, *, contact_start=None,
                   constants=None, values=None, parameter_ops=(), stream=False):
    """Use compact replay outputs or DMA into the resident family's full-field aliases."""
    if bound > _conv.CAPACITY:
        raise _conv.CapacityError(f'{bound} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    ninputs = len(inputs)
    targets = tuple(cx.fields[name].slot for name in outputs)
    prefix = (128, cx.G)
    total = make_constraint_layout(model).nefc_max
    widths = {'efc_J': model.nv, 'efc_solref': 2, 'efc_solimp': 5}
    names = inputs + outputs
    types = tuple(np.int32 if name in ('contact_geom', 'contact_cand', 'efc_active') else np.float32 for name in names)
    arguments = list(shapes[:ninputs])
    slots = None
    sliced = 0
    if contact_start is not None:
        slots = slice(contact_start, contact_start + count)
        capacity = make_contact_layout(model).ncon_max
        sliced = sum(name.startswith('contact_') for name in inputs)
        for index in range(sliced):
            arguments[index] = (*prefix, capacity, shapes[index][-1])
    arguments.extend((*prefix, total, widths.get(name, 1)) for name in outputs)
    split = int(bool(parameter_ops) and outputs[0] == 'efc_J')
    jac = targets[0] if stream else -1
    resident_ops = []
    for op, dest, left, right in ops:
        if op == 'dma_store':
            slot, offset, pattern = dest
            pitch = total * model.nv
            dest = (slot, offset + start * model.nv, ((cx.G * pitch, 128), (pitch, cx.G), *pattern[2:]))
        resident_ops.append((op, dest, left, right))

    def store(source, target):
        if target is None:
            target = nl.ndarray(source.shape, dtype=source.dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=source)
        else:
            nisa.dma_copy(dst=target[:, :, start:start + count, :],
                          src=source.reshape((*prefix, count, target.shape[-1])))
        return target

    @nki.jit
    def contact_rows(arg0, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None,
                     arg8=None, arg9=None, arg10=None, arg11=None, arg12=None, arg13=None, arg14=None,
                     arg15=None, arg16=None, arg17=None, arg18=None, arg19=None, arg20=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13,
                arg14, arg15, arg16, arg17, arg18, arg19, arg20)
        resident = args[ninputs] is not None
        buffers = []
        for index, shape in enumerate(shapes):
            if index == jac and resident:
                buffers.append(args[ninputs])
            else:
                buffers.append(nl.ndarray(shape, dtypes[index], buffer=nl.shared_hbm if index == jac else nl.sbuf))
        for index in range(ninputs):
            source = args[index]
            if resident and index < sliced:
                source = source[:, :, contact_start:contact_start + count, :]
            nisa.dma_copy(dst=buffers[index], src=source)
        if constants is not None:
            nisa.dma_copy(dst=buffers[constants.slot], src=_conv.shared_constant(values))
        execute(buffers, parameter_ops if split else (*parameter_ops, *ops))
        results = []
        for index in range(split, len(targets)):
            results.append(store(buffers[targets[index]], args[ninputs + index]))
        if split:
            execute(buffers, resident_ops if resident else ops)
            matrix = buffers[targets[0]]
            if not stream:
                matrix = store(matrix, args[ninputs])
            return (matrix, *results)
        return tuple(results)

    return _FamilyKernel(binding.segment, binding.reads, binding.writes, cx.G, cx.instructions, bound,
                         contact_rows, tuple(arguments), types, names, outputs, slice(start, start + count), slots,
                         shapes[:ninputs])


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    try:
        return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))
    except _conv.CapacityError as error:
        table = tables(m)
        rows = len(table[0]) if table is not None else 0
        raise _conv.CapacityError(f'nbody={m.nbody} nv={m.nv} rows={rows} G={G}: {error}') from error


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
