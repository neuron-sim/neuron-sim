"""Resident solver objective. Emitters borrow inputs; returned tiles belong to the caller."""

from math import sqrt

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import matvec as _matvec, prim_recip, prim_rsqrt
from neuron_sim.solver.core import dense_mass as _dense_mass
from neuron_sim.solver.core.solver_common.static import cone_rows
from neuron_sim.types import SolverType


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == 'sum_rows':
            source = _conv._view(slots, left).permute((0, 1, 3, 2))
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=source, op=nl.add, axis=(3,),
                               engine=nisa.vector_engine)
        elif op == 'stride_copy':
            dst = _conv._view(slots, dest)[:, :, ::right[0], :]
            src = _conv._view(slots, left)[:, :, ::right[1], :]
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
        else:
            _matvec.execute_ops(slots, ((op, dest, left, right),))


def _issue(cx, op, dst, src, arg=None):
    cx.ops.append((op, dst.ref(), src.ref(), arg))
    cx.instructions['Vector'] += 1


class _Scratch:
    def __init__(self, cx):
        self.cx = cx
        self.temps = []

    def keep(self, tile):
        self.temps.append(tile)
        return tile

    def op(self, *args):
        return self.keep(self.cx.binary(*args))

    def select(self, *args):
        return self.keep(self.cx.select(*args))

    def close(self):
        for tile in self.temps:
            self.cx.release(tile)


def _friction(cx, residual, mass, loss, enabled, state, extra, penalty):
    scratch = _Scratch(cx)
    op = scratch.op
    safe = scratch.select(op('greater', op('abs', mass), op('fill', mass, 0.)), mass, 1e-15)
    bound = op('mul', loss, scratch.keep(prim_recip.emit_recip(cx, safe)))
    magnitude = op('abs', residual)
    inside = op('greater', bound, magnitude)
    cx.issue('mul', state, enabled, inside)
    outside = op('sub', enabled, state)
    sign_loss = scratch.select(op('lt', residual, 0.), loss, op('neg', loss))
    cx.issue('copy', extra, scratch.select(outside, sign_loss, 0.))
    if penalty is not None:
        linear_cost = op('mul', loss, op('sub', magnitude, op('scale', bound, 0.5)))
        cx.issue('copy', penalty, scratch.select(outside, linear_cost, 0.))
    scratch.close()


def _groups(model):
    cones = cone_rows(model)
    start = 0
    while start < len(cones.rows):
        width = int(cones.valid[start].sum())
        end = start + 1
        while (end < len(cones.rows) and cones.valid[end].sum() == width and
               cones.rows[end, 0] == cones.rows[end - 1, 0] + width and cones.slots[end] == cones.slots[end - 1] + 1):
            end += 1
        yield start, end - start, int(cones.rows[start, 0]), int(cones.slots[start]), width
        start = end


def _cones(cx, model, fields, jar, fri, state, extra, penalty, dm, velocity, hessian):
    for start, count, address, _, width in _groups(model):
        scratch = _Scratch(cx)
        op = scratch.op
        coefficients = fri.rows(start, count)
        scaled = velocity.rows(start, count)
        normal_rows = (count - 1) * width + 1

        def gather(src, axis, scratch=scratch, count=count, address=address, normal_rows=normal_rows, width=width):
            result = scratch.keep(cx.temp(count, 1))
            _issue(cx, 'stride_copy', result, src.rows(address + axis, normal_rows), (1, width))
            return result

        def scatter(dst, axis, src, address=address, normal_rows=normal_rows, width=width):
            _issue(cx, 'stride_copy', dst.rows(address + axis, normal_rows), src, (width, 1))

        cx.issue('fill', scaled, scaled, 0.)
        normal_residual = gather(jar, 0)
        cx.issue('mul', scaled.cols(0), normal_residual, coefficients.cols(0))
        for axis in range(1, width):
            cx.issue('mul', scaled.cols(axis), gather(jar, axis), coefficients.cols(axis))
        mu = coefficients.cols(0)
        normal = scaled.cols(0)
        tangents = scaled.cols(1, 5)
        norm2 = scratch.keep(cx.temp(count, 1))
        cx.issue('sum_cols', norm2, op('mul', tangents, tangents))
        positive = op('greater', norm2, op('fill', norm2, 0.))
        invnorm = scratch.keep(prim_rsqrt.emit_rsqrt(cx, scratch.select(positive, norm2, 1.)))
        length = op('mul', norm2, invnorm)
        edge = op('add', op('mul', mu, normal), length)
        bottom = scratch.select(positive, op('le', edge, 0.), op('lt', normal, 0.))
        middle = op('mul', op('greater', op('mul', mu, length), normal), op('greater', edge, op('fill', edge, 0.)))
        middle = op('mul', op('mul', middle, positive), gather(fields['efc_active'], 0))
        mu2 = op('mul', mu, mu)
        denom = op('mul', mu2, op('offset', mu2, 1.))
        safe = scratch.select(op('ge', denom, 1e-15), denom, 1e-15)
        weight = dm.rows(start, count)
        cx.issue('mul', weight, gather(fields['efc_D'], 0), scratch.keep(prim_recip.emit_recip(cx, safe)))
        delta = scratch.select(middle, op('mul', mu, op('sub', normal_residual, length)), 0.)
        if penalty is not None:
            scatter(penalty, 0, op('mul', op('scale', weight, 0.5), op('mul', delta, delta)))
        radial = op('mul', op('mul', op('neg', weight), delta), mu)
        units = [None] + [scratch.select(middle, op('mul', scaled.cols(axis), invnorm), 0.)
                          for axis in range(1, width)]
        for axis in range(width):
            mask = gather(fields['efc_active'], axis)
            force = radial if not axis else op('mul', op('mul', op('neg', radial), units[axis]),
                                               coefficients.cols(axis))
            scatter(extra, axis, scratch.select(mask, force, 0.))
            scatter(state, axis, op('mul', mask, bottom))
        if hessian is not None:
            ratio = op('mul', scratch.select(middle, op('mul', mu, normal), 0.), invnorm)
            curve = op('sub', mu2, ratio)
            factor = scratch.select(middle, weight, 0.)
            for row in range(width):
                for col in range(row, width):
                    cell = _Scratch(cx)
                    value = cell.op('mul', cell.op('mul', factor, coefficients.cols(row)), coefficients.cols(col))
                    if row:
                        entry = cell.op('mul', cell.op('mul', ratio, units[row]), units[col])
                        if row == col:
                            entry = cell.op('add', entry, curve)
                        value = cell.op('mul', entry, value)
                    elif col:
                        value = cell.op('mul', cell.op('mul', cell.op('neg', mu), units[col]), value)
                    block = hessian.rows(start, count)
                    cx.issue('copy', block.cols(6 * row + col), value)
                    if row != col:
                        cx.issue('copy', block.cols(6 * col + row), value)
                    cell.close()
        scratch.close()


def _sum(cx, vector):
    total = cx.temp(1, 1)
    if vector.shape[0]:
        _issue(cx, 'sum_rows', total, vector)
    else:
        cx.issue('fill', total, total, 0.)
    return total


def emit_update_constraint(cx, model, fields, jaref, ma, fri, *, objective=True):
    """Reevaluate resident residual and inertia product; no HBM or renewed J·qacc.

    ``objective=False`` emits only the constraint force (``efc_force``, ``active``, ``qfrc_constraint``, and the
    cone scratch ``dm`` and ``u``): no penalty, cost, Gauss term or Newton cone Hessian, so ``ma`` and the
    ``qacc``, ``qacc_smooth`` and ``qfrc_smooth`` fields are not read. The force comes from the same
    instructions as with them.
    """
    layout = make_constraint_layout(model)
    rows = layout.nefc_max
    count = len(cone_rows(model).slots)
    dm, velocity = cx.temp(count, 1), cx.temp(count, 6)
    hessian = newton = None
    if objective:
        hessian = cx.temp(count, 36) if count and model.opt.solver == SolverType.NEWTON else cx.temp(1, 1)
        cx.issue('fill', hessian, hessian, 0.)
        newton = hessian if count and model.opt.solver == SolverType.NEWTON else None
    enabled, mass = fields['efc_active'], fields['efc_D']
    force, active = cx.temp(rows, 1), cx.temp(rows, 1, nl.int32)
    scratch = _Scratch(cx)
    if rows:
        jar = scratch.select(enabled, jaref, 0.)
        state = scratch.op('lt', jar, 0.)
        if layout.ne:
            cx.issue('copy', state.rows(0, layout.ne), enabled.rows(0, layout.ne))
        extra = scratch.op('fill', jar, 0.)
        penalty = scratch.op('fill', jar, 0.) if objective else None
        if layout.nf:
            def loss_slice(tile):
                return None if tile is None else tile.rows(layout.ne, layout.nf)
            _friction(cx, *(loss_slice(tile) for tile in (jar, mass, fields['efc_frictionloss'], enabled,
                                                          state, extra, penalty)))
        _cones(cx, model, fields, jar, fri, state, extra, penalty, dm, velocity, newton)
        cx.issue('copy', active, state)
        quadratic = scratch.select(state, jar, 0.)
        cx.issue('mul', force, mass, quadratic)
        if objective:
            cx.issue('scale', quadratic, quadratic, 0.5)
            cx.issue('mul', quadratic, quadratic, force)
            cx.issue('add', penalty, penalty, quadratic)
        cx.issue('sub', force, extra, force)
        cost = _sum(cx, penalty) if objective else None
    else:
        cost = _sum(cx, force) if objective else None
    scratch.close()
    qfrc = _matvec.emit_jtf(cx, fields['efc_J'], force)
    if not objective:
        return dict(efc_force=force, active=active, qfrc_constraint=qfrc, dm=dm, u=velocity)
    scratch = _Scratch(cx)
    diff = scratch.op('sub', ma, fields['qfrc_smooth'])
    change = scratch.op('sub', fields['qacc'], fields['qacc_smooth'])
    gauss = _sum(cx, scratch.op('mul', diff, change))
    cx.issue('scale', gauss, gauss, 0.5)
    cx.issue('add', cost, cost, gauss)
    scratch.close()
    return dict(efc_force=force, active=active, qfrc_constraint=qfrc, gauss=gauss, cost=cost,
                dm=dm, u=velocity, h=hessian)


def emit_cone_friction(cx, model, fields):
    """The cone coefficients ``fri`` (one row per contact cone: mu over sqrt(impratio), then the friction
    coefficients) from ``fields['contact_friction']``, a caller-owned tile."""
    fri = cx.temp(len(cone_rows(model).slots), 6)
    for start, count, _, slot, width in _groups(model):
        packed = fri.rows(start, count)
        friction = fields['contact_friction'].rows(slot, count)
        cx.issue('fill', packed, packed, 0.)
        cx.issue('scale', packed.cols(0), friction.cols(0), 1. / sqrt(model.opt.impratio))
        cx.issue('copy', packed.cols(1, width - 1), friction.cols(0, width - 1))
    return fri


def emit_init_context(cx, model, fields, *, objective=True):
    """The solver context at ``fields['qacc']``; ``objective=False`` as in :func:`emit_update_constraint`, without
    ``Ma`` (``M`` is not read)."""
    jar = _matvec.emit_jv(cx, fields['efc_J'], fields['qacc'])
    if jar.shape[0]:
        cx.issue('sub', jar, jar, fields['efc_aref'])
    ma = _dense_mass.emit_mass_product(cx, model, fields, fields['qacc']) if objective else None
    fri = emit_cone_friction(cx, model, fields)
    if not objective:
        return dict(Jaref=jar, fri=fri, **emit_update_constraint(cx, model, fields, jar, ma, fri, objective=False))
    return dict(Jaref=jar, Ma=ma, fri=fri, **emit_update_constraint(cx, model, fields, jar, ma, fri))


def build(model, G=1, *, update_only=False):
    try:
        return model.cache((__name__, G, update_only), lambda: _build(model, G, update_only))
    except _conv.CapacityError as error:
        raise _conv.CapacityError(f'nv={model.nv}, nefc_max={make_constraint_layout(model).nefc_max}, '
                                  f'G={G}: {error}') from error


def _build(model, group, update_only):
    cx = _conv.Context(group)
    rows, dofs = make_constraint_layout(model).nefc_max, model.nv
    inputs = dict(efc_J=(rows, dofs), efc_D=(rows, 1), efc_active=(rows, 1), efc_frictionloss=(rows, 1),
                  qacc=(dofs, 1), qacc_smooth=(dofs, 1), qfrc_smooth=(dofs, 1))
    if update_only:
        inputs.update(Jaref=(rows, 1), Ma=(dofs, 1), fri=(len(cone_rows(model).slots), 6))
    else:
        inputs.update(efc_aref=(rows, 1), M=(len(model.M_colind), 1),
                      contact_friction=(len(make_contact_layout(model).contact_dim), 5))
    fields = {key: cx.temp(*shape, nl.int32 if key == 'efc_active' else nl.float32) for key, shape in inputs.items()}
    results = (emit_update_constraint(cx, model, fields, fields['Jaref'], fields['Ma'], fields['fri']) if update_only
               else emit_init_context(cx, model, fields))
    sources = tuple(key for key in fields if all(fields[key].shape))
    outputs = tuple(key for key in results if all(results[key].shape))
    indices = tuple(fields[key].slot for key in sources)
    targets = tuple(results[key].slot for key in outputs)
    shapes, types, ops, peak = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops), cx.peak
    cx.instructions['DMA'] += len(indices) + len(targets)

    def lower(args):
        assert peak <= nl.tile_size.sbuf_fmax_bytes
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) if shape[2] and shape[3] else None
                 for index, shape in enumerate(shapes)]
        for pos, index in enumerate(indices):
            nisa.dma_copy(dst=slots[index], src=args[pos])
        execute_ops(slots, ops)
        arrays = []
        for index in targets:
            out = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            arrays.append(out)
        return tuple(arrays)

    @nki.jit
    def kernel(input0, input1, input2, input3=None, input4=None, input5=None, input6=None, input7=None,
               input8=None, input9=None):
        return lower((input0, input1, input2, input3, input4, input5, input6, input7, input8, input9))

    return _conv.Kernel('_solver', tuple(fields), tuple(results), group, cx.instructions, peak, kernel,
                        tuple(shapes[index] for index in indices),
                        tuple(np.int32 if key == 'efc_active' else np.float32 for key in sources), sources, outputs)
