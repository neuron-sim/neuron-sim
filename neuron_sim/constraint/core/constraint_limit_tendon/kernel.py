"""Tendon limits: environment partitions, resident family-local output rows."""

from dataclasses import dataclass

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.constraint.core.constraint_limit_tendon.static import BINDING, row_table
from neuron_sim.types import EnableBit


def emit(cx, model, constants):
    """Borrow full tendon inputs, family-local output views and [row,10] coefficients.

    Lower the resulting graph with _convex.execute_ops (free-axis expand).
    """
    table = row_table(model)
    if table is None:
        return
    if model.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError('tendon limits with SLEEP')
    _, ids, signs, _, columns = table
    work = _convex._Work(cx)
    for lower in range(0, len(ids), 2):
        tendon = int(ids[lower])
        length = cx.fields['ten_length'].rows(tendon, 1)
        jac = cx.fields['ten_J'].rows(tendon, 1)
        available = None
        if columns is None:
            zeros = work.op('le', work.op('abs', jac), 0.)
            all_zero = work.temp(1, 1)
            cx.issue('min_cols', all_zero, zeros)
            available = work.op('lt', all_zero, 1.)
            work.keep(available)
        for row in (lower, lower + 1):
            coeff = constants.rows(row, 1)
            bound, margin = coeff.cols(0), coeff.cols(1)
            distance = (work.op('sub', length, bound) if signs[row] > 0 else
                        work.op('sub', bound, length))
            mask = work.op('greater', margin, distance)
            if available is not None:
                cx.issue('mul', mask, mask, available)
            elif not columns[row]:
                cx.issue('fill', mask, mask, 0.)
            values = (jac if signs[row] > 0 else work.op('neg', jac), distance, margin, None, mask,
                      work.op('sub', distance, margin), coeff.cols(2), coeff.cols(3, 2), coeff.cols(5, 5))
            for name, value in zip(BINDING.writes, values, strict=True):
                dest = cx.fields[name].rows(row, 1)
                if name == 'efc_active':
                    cx.issue('copy', dest, mask)
                elif value is None:
                    cx.issue('fill', dest, dest, 0.)
                else:
                    cx.issue('mul', dest, value, work.expand(mask, dest.shape))
            work.keep(available)
        work.keep()


@dataclass
class _FamilyKernel(_conv.Kernel):
    rows: slice | None = None

    def batches(self, data):
        size = 128 * self.G
        names = self.input_names
        if names[-len(self.writes):] == self.writes:
            names = names[:-len(self.writes)]
        for start in range(0, data.nenv, size):
            env = np.arange(start, start + size)
            env[env >= data.nenv] = 0
            yield tuple(getattr(data, name)[env].reshape(shape)
                        for name, shape in zip(names, self.shapes[:len(names)], strict=True))

    def simulate(self, data):
        if data.dtype != np.float32:
            raise TypeError('kernel simulation requires float32 Data')
        updates = {name: getattr(data, name).copy() for name in self.writes} if self.rows is not None else {}
        size = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            result = nki.simulate(self.function)(*args)
            if self.rows is not None:
                start = batch * size
                for name, tile in zip(self.writes, result, strict=True):
                    dest = updates[name][start:start + size, self.rows]
                    dest[:] = tile.reshape(size, *dest.shape[1:])[:len(dest)]
        return data.replace(**updates) if updates else data


@nki.jit
def _empty(time):
    return time


def _build(model, group):
    cx = _conv.Context(group)
    table = row_table(model)
    interface = (BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions)
    if table is None:
        return _FamilyKernel(*interface, 0, _empty, ((128, group),), input_names=('time',), output_names=('time',))
    rows, ids, _, bounds, _ = table
    for name, width in zip(BINDING.reads, (1, model.nv), strict=True):
        cx.fields[name] = cx.temp(model.ntendon, width)
    for name, width in zip(BINDING.writes, (model.nv, 1, 1, 1, 1, 1, 1, 2, 5), strict=True):
        cx.fields[name] = cx.temp(len(ids), width, nl.int32 if name == 'efc_active' else nl.float32)
    coeff = cx.temp(len(ids), 10)
    packed = np.concatenate((bounds[:, None], model.tendon_margin[ids, None], model.tendon_invweight0[ids, None],
                             model.tendon_solref_lim[ids], model.tendon_solimp_lim[ids]), axis=1).astype(np.float32)
    coeff_slot = coeff.slot
    values = np.broadcast_to(packed, cx.shapes[coeff_slot]).copy()
    emit(cx, model, coeff)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += 3 + len(outputs)
    first, stop = rows.start, rows.stop
    total = make_constraint_layout(model).nefc_max
    banks = tuple((128, group, total, shapes[index][-1]) for index in outputs)

    @nki.jit
    def kernel(length, jac, row_jac=None, pos=None, margin=None, loss=None, active=None, imp=None, weight=None,
               ref=None, impedance=None):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        nisa.dma_copy(dst=slots[0], src=length)
        nisa.dma_copy(dst=slots[1], src=jac)
        nisa.dma_copy(dst=slots[coeff_slot], src=_conv.shared_constant(values))
        _convex.execute_ops(slots, ops)
        if row_jac is not None:
            fields = (row_jac, pos, margin, loss, active, imp, weight, ref, impedance)
            for index in range(len(outputs)):
                nisa.dma_copy(dst=fields[index][:, :, first:stop, :], src=slots[outputs[index]])
            return fields
        result = []
        for slot in outputs:
            field = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=slots[slot])
            result.append(field)
        return tuple(result)

    return _FamilyKernel(*interface, cx.peak, kernel, shapes[:2] + banks,
                         input_dtypes=(np.float32, np.float32, *(dtypes[index] for index in outputs)),
                         input_names=BINDING.reads + BINDING.writes, rows=rows)


def build(m, G=1):
    def factory():
        try:
            return _build(m, G)
        except _conv.CapacityError as error:
            raise _conv.CapacityError(f'ntendon={m.ntendon}, nv={m.nv}, G={G}: {error}') from error

    return m.cache((__name__, G), factory)


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
