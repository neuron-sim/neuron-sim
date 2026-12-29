"""Connect rows, with environment prefix [128,G] and row-major family-local J."""

from dataclasses import dataclass

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.constraint.core import efc_jac as _efc_jac
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.constraint.core.constraint_equality_connect.static import BINDING, connect_table


def _endpoint(cx, model, index, end, site):
    bodies, anchors, sites = end
    body = int(bodies[index])
    if site is None:
        anchor = cx.temp(1, 3)
        for axis, value in enumerate(anchors[index]):
            cx.issue('fill', anchor.cols(axis), anchor.cols(axis), float(value))
        point = _math.emit_mat_vec(cx, cx.fields['xmat'].rows(body, 1), anchor)
        cx.release(anchor)
        cx.issue('add', point, point, cx.fields['xpos'].rows(body, 1))
    else:
        point = cx.binary('copy', cx.fields['site_xpos'].rows(int(sites[site]), 1))
    jac = None
    if model.nv:
        jac, rot = _efc_jac.emit_jac(cx, model, cx.fields['cdof'], cx.fields['subtree_com'], point, (body,))
        cx.release(rot)
    return point, jac


def emit(cx, model, constants=None):
    """Write family-local output views. J uses (rows*nv,1), other fields (rows,width)."""
    model = model.cast(np.float32)
    table = connect_table(model)
    if table is None:
        return
    rows, ids, sites, ends, weights, solrefs, solimps = table
    site_lookup = {int(index): ordinal for ordinal, index in enumerate(sites)}
    for index, eqid in enumerate(ids):
        mask = cx.binary('copy', cx.fields['eq_active'].rows(int(eqid), 1))
        first, jac1 = _endpoint(cx, model, index, ends[0], site_lookup.get(index))
        second, jac2 = _endpoint(cx, model, index, ends[1], site_lookup.get(index))
        pos = cx.binary('sub', first, second)
        cx.release(first)
        cx.release(second)
        square = _math.emit_dot3(cx, pos, pos)
        zero = cx.binary('le', square, 0.)
        one = cx.binary('fill', square, 1.)
        safe = cx.select(zero, one, square)
        cx.release(zero)
        cx.release(one)
        inverse = emit_rsqrt(cx, safe)
        cx.release(safe)
        length = cx.binary('mul', square, inverse)
        cx.release(square)
        cx.release(inverse)
        for axis, absolute in enumerate(rows[index]):
            row = int(absolute - rows[0, 0])
            if model.nv:
                target = cx.fields['efc_J'].rows(row * model.nv, model.nv)
                cx.issue('sub', target, jac1.cols(axis), jac2.cols(axis))
                cx.issue('mul_rows', target, target, mask)
            cx.issue('mul', cx.fields['efc_pos'].rows(row, 1), pos.cols(axis), mask)
            cx.issue('mul', cx.fields['efc_pos_imp'].rows(row, 1), length, mask)
            cx.issue('copy', cx.fields['efc_active'].rows(row, 1), mask)
            for name in ('efc_margin', 'efc_frictionloss'):
                dest = cx.fields[name].rows(row, 1)
                cx.issue('fill', dest, dest, 0.)
            for name, values in (('efc_invweight', (weights[index],)), ('efc_solref', solrefs[index]),
                                 ('efc_solimp', solimps[index])):
                for col, value in enumerate(values):
                    cx.issue('scale', cx.fields[name].rows(row, 1).cols(col), mask, float(value))
        for tile in (pos, length, mask):
            cx.release(tile)
        if model.nv:
            cx.release(jac1)
            cx.release(jac2)


@dataclass
class _FamilyKernel(_conv.Kernel):
    """Host replay consumers exchange compact tiles; resident bindings use full fields."""

    start: int = 0
    count: int = 0
    rows: slice | tuple | None = None
    local: _conv.Kernel | None = None

    def __post_init__(self):
        if self.rows is None and self.count:
            self.rows = slice(self.start, self.start + self.count)

    def batches(self, data):
        if self.local is not None:
            return self.local.batches(data)
        return super().batches(data)

    def simulate(self, data):
        if self.rows is None:
            for args in self.batches(data):
                self.simulate_batch(*args)
            return data
        fields = {name: getattr(data, name).copy() for name in self.writes}
        compact = data.replace(**{name: field[:, self.rows] for name, field in fields.items()})
        local = self.local.simulate(compact) if self.local is not None else super().simulate(compact)
        for name, field in fields.items():
            field[:, self.rows] = getattr(local, name)
        return data.replace(**fields)


def family_kernel(model, binding, cx, inputs, start, count, execute, coeff=None, values=None, *, compact=True):
    """Bind full HBM fields in place, keeping only the family's rows in SBUF."""
    total = make_constraint_layout(model).nefc_max
    outputs = tuple(name for name in binding.writes if name in cx.fields) if count else ()
    widths = {'efc_J': model.nv, 'efc_solref': 2, 'efc_solimp': 5}
    prefix = (128, cx.G)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    destinations = tuple(cx.fields[name].slot for name in outputs)
    ninputs = len(inputs)
    cx.instructions['DMA'] += ninputs + len(outputs) + int(coeff is not None)

    @nki.jit
    def rows_kernel(arg0, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None,
                    arg8=None, arg9=None, arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13, arg14, arg15)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(ninputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        if coeff is not None:
            nisa.dma_copy(dst=slots[coeff.slot], src=_conv.shared_constant(values))
        execute(slots, ops)
        results = []
        for index, slot in enumerate(destinations):
            target = args[ninputs + index]
            if target is None:
                target = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
                nisa.dma_copy(dst=target, src=slots[slot])
            else:
                nisa.dma_copy(dst=target[:, :, start:start + count, :],
                              src=slots[slot].reshape((*prefix, count, target.shape[-1])))
            results.append(target)
        return tuple(results)

    @nki.jit
    def identity(time):
        tile = nl.ndarray((*prefix, 1), nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=tile, src=time)
        nisa.dma_copy(dst=time, src=tile)
        return time

    if count:
        names = tuple(inputs) + outputs
        arguments = shapes[:ninputs] + tuple((*prefix, total, widths.get(name, 1)) for name in outputs)
        function = rows_kernel
    else:
        names = outputs = ('time',)
        arguments = ((*prefix, 1),)
        function = identity
        cx.instructions['DMA'] = 2
    types = tuple(np.int32 if name in ('eq_active', 'efc_active') else np.float32 for name in names)
    bound = cx.slot_bytes if count else 4 * cx.G
    if bound > _conv.CAPACITY:
        raise _conv.CapacityError(f'{bound} bytes/partition exceeds {_conv.CAPACITY}')
    spec = (binding.segment, binding.reads, binding.writes, cx.G, cx.instructions, bound, function)
    if count and not compact:
        return _conv.Kernel(*spec, arguments, types, names, outputs)
    kernel = _FamilyKernel(*spec, arguments, types, names, outputs, start, count)
    if count:
        kernel.local = _conv.Kernel(*spec, arguments[:ninputs], types[:ninputs], tuple(inputs), outputs)
    return kernel


def _build(model, group):
    cx = _conv.Context(group)
    table = connect_table(model)
    rows = table[0].size if table is not None else 0
    start = int(table[0][0, 0]) if rows else 0
    in_sizes = ((model.nbody, 3), (model.nbody, 9), (model.nsite, 3), (model.nv, 6),
                (model.nbody, 3), (model.neq, 1))
    for name, size in zip(BINDING.reads, in_sizes, strict=True):
        if size[0] and rows:
            cx.fields[name] = cx.temp(*size, dtype=nl.int32 if name == 'eq_active' else nl.float32)
    inputs = tuple(cx.fields)
    for name, width in zip(BINDING.writes, (model.nv, 1, 1, 1, 1, 1, 1, 2, 5), strict=True):
        if rows and width:
            size = (rows * width, 1) if name == 'efc_J' else (rows, width)
            cx.fields[name] = cx.temp(*size, dtype=nl.int32 if name == 'efc_active' else nl.float32)
    emit(cx, model)
    return family_kernel(model, BINDING, cx, inputs, start, rows, _conv.execute_ops)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    try:
        return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))
    except _conv.CapacityError as error:
        raise _conv.CapacityError(f'nbody={m.nbody} nv={m.nv} neq={m.neq} G={G}: {error}') from error


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
