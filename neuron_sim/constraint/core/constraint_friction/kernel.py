"""Static friction rows, with independent environments on the partition axis."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv
from neuron_sim.constraint.core.constraint_friction.static import BINDING, tables


class _FrictionKernel(conv.Kernel):
    def batches(self, data):
        """Replay uses float32 ports, while resident buffers use physical field types."""
        for batch in super().batches(data):
            yield tuple(array.astype(np.float32, copy=False) for array in batch)


def constant_blocks(model):
    """Yield (field, absolute row, host values) for the read-only tiles consumed by emit."""
    for family, rows, _, ids in tables(model):
        count = len(ids)
        if family == 'friction_dof':
            jac = np.zeros((count, model.nv), np.float32)
            jac[np.arange(count), ids] = 1
            yield 'efc_J', rows.start, jac
            loss, weight = model.dof_frictionloss, model.dof_invweight0
            ref, imp = model.dof_solref, model.dof_solimp
        else:
            loss, weight = model.tendon_frictionloss, model.tendon_invweight0
            ref, imp = model.tendon_solref_fri, model.tendon_solimp_fri
        for name, value in (('efc_frictionloss', loss), ('efc_invweight', weight),
                            ('efc_solref', ref), ('efc_solimp', imp)):
            yield name, rows.start, value[ids].reshape(count, -1)
        for name in ('efc_pos', 'efc_margin', 'efc_pos_imp', 'efc_active'):
            yield name, rows.start, np.full((count, 1), name == 'efc_active', np.float32)


def emit(cx, model, constants, *, row_origin=0, packed_tendons=False):
    """Copy resident (field, absolute first row, constant tile) blocks and selected tendon rows."""
    for name, first, tile in constants:
        cx.issue('copy', cx.fields[name].rows(first - row_origin, tile.shape[0]), tile)
    for family, rows, _, ids in tables(model):
        if family == 'friction_tendon' and model.nv:
            for offset, tendon in enumerate(ids):
                cx.issue('copy', cx.fields['efc_J'].rows(rows.start + offset - row_origin, 1),
                         cx.fields['ten_J'].rows(offset if packed_tendons else int(tendon), 1))


@nki.jit
def _empty(time):
    return time


def _build(model, group):
    layout = make_constraint_layout(model)
    cx = conv.Context(group)
    prefix = (128, group)
    if not layout.nefc_max:
        return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                           _empty, (prefix,), input_names=('time',), output_names=('time',))
    start, count, total = layout.ne, layout.nf, layout.nefc_max
    stop = start + count
    widths = {'efc_J': model.nv, 'efc_solref': 2, 'efc_solimp': 5}
    names = tuple(name for name in BINDING.writes if widths.get(name, 1))
    shapes = tuple((*prefix, total, widths.get(name, 1)) for name in names)
    tendon_ids = tuple(int(tendon) for family, _, _, ids in tables(model) if family == 'friction_tendon'
                       and model.nv for tendon in ids)
    inputs = names + (('ten_J',) if tendon_ids else ())
    types = tuple(nl.int32 if name == 'efc_active' else nl.float32 for name in inputs)
    input_shapes = shapes + (((*prefix, model.ntendon, model.nv),) if tendon_ids else ())
    if tendon_ids:
        cx.fields['ten_J'] = cx.temp(len(tendon_ids), model.nv)
    for name in names:
        if count:
            cx.fields[name] = cx.temp(count, widths.get(name, 1))
    constants, loads = [], []
    for name, first, value in constant_blocks(model):
        tile = cx.temp(*value.shape)
        constants.append((name, first, tile))
        loads.append((tile.slot, np.broadcast_to(value, (*prefix, *value.shape)).astype(np.float32)))
    emit(cx, model, constants, row_origin=start, packed_tendons=True)
    field_slots = tuple(cx.fields[name].slot for name in names) if count else ()
    slots_shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(loads) + len(field_slots) + len(tendon_ids)

    spans = []
    for _, _, _, width in shapes:
        chunks = []
        for begin, end in ((0, start), (stop, total)):
            block = max(1, 1024 // width)
            for first in range(begin, end, block):
                chunks.append((first, min(first + block, end)))
        spans.append(tuple(chunks))
        cx.instructions['DMA'] += 2 * len(chunks)
    scratch_width = max(((end - first) * shape[-1] for shape, chunks in zip(shapes, spans, strict=True)
                         for first, end in chunks), default=0)
    if scratch_width:
        cx.temp(1, scratch_width)

    @nki.jit
    def kernel(arg0, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None,
               arg8=None, arg9=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in slots_shapes]
        for offset, tendon in enumerate(tendon_ids):
            nisa.dma_copy(dst=slots[0][:, :, offset:offset+1, :], src=args[len(names)][:, :, tendon:tendon+1, :])
        for slot, values in loads:
            nisa.dma_copy(dst=slots[slot], src=conv.shared_constant(values))
        conv.execute_ops(slots, ops)
        if scratch_width:
            scratch = nl.ndarray((*prefix, scratch_width), nl.float32, buffer=nl.sbuf)
        results = []
        for index in range(len(names)):
            result = nl.ndarray(shapes[index], args[index].dtype, buffer=nl.shared_hbm)
            if count:
                nisa.dma_copy(dst=result[:, :, start:stop, :], src=slots[field_slots[index]])
            width = shapes[index][-1]
            for first, end in spans[index]:
                length = (end - first) * width
                scratch_view = scratch[:, :, :length]
                flat_shape = (*prefix, total * width)
                nisa.dma_copy(dst=scratch_view, src=args[index].reshape(flat_shape)[:, :, first*width:end*width])
                nisa.dma_copy(dst=result.reshape(flat_shape)[:, :, first*width:end*width], src=scratch_view)
            results.append(result)
        return tuple(results)

    return _FrictionKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                           kernel, input_shapes, input_dtypes=types, input_names=inputs, output_names=names)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    try:
        return m.cache((__name__, G), lambda: _build(m, G))
    except conv.CapacityError as error:
        raise conv.CapacityError(f'nv={m.nv}, ntendon={m.ntendon}, nf={make_constraint_layout(m).nf}, '
                                 f'G={G}: {error}') from error


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
