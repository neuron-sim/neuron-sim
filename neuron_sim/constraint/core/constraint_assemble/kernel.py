"""Resident constraint assembly. Lower the combined stream with execute_ops.

``build`` checks the SBUF bytes per partition twice. Before emitting, the working estimate must fit. After
emitting, the slots are placed with ``hessian_matrix_engine.slot_allocation``, which also counts the
``nc_transpose`` identity when the stream has Tensor-engine instructions (``efc_jac`` emits them) and packs the
slots when they no longer fit beside it. A build that does not fit raises ``CapacityError`` naming ``nv``, the
constraint rows of each family, the contact slots and ``G``.
"""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.launcher import MissingSegment
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.constraint.core import constraint_finish as finish
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.constraint.core import efc_jac as _efc_jac, weld_rotation_jdotv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.constraint.core.constraint_equality_weld import kernel as constraint_equality_weld
from neuron_sim.rigid.core import point_jdot_velocity
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.solver.newton import hessian_matrix_engine
from neuron_sim.constraint.core.constraint_assemble.static import BINDING
from neuron_sim.types import DisableBit, ObjType


def _writers(layout):
    writers = {}
    for family in layout.families:
        name = 'friction' if family.name.startswith('friction_') else family.name
        if name in writers:
            continue
        path = f'constraint_{name}'
        try:
            writers[name] = ops.locate(path, 'kernel')
        except ops.MissingOperator as error:
            if not error.concerns(path, 'kernel'):
                raise
            raise MissingSegment(f'Missing {ops.label(path, "kernel")} for constraint family {family.name}') from error
    return writers


def _kb(model, ref, imp):
    time, ratio = ref
    maximum = min(max(imp[1], np.float32(.0001)), np.float32(.9999))
    if (time > 0) != (ratio > 0):
        time, ratio = np.float32(.02), np.float32(1)
    if time <= 0:
        return -time / (maximum * maximum), -ratio / maximum
    if not model.opt.disableflags & DisableBit.REFSAFE:
        time = max(time, np.float32(2 * model.opt.timestep))
    scale = maximum * time
    spring = scale * ratio
    return 1 / max(spring * spring, finish.MINVAL), 2 / max(scale, finish.MINVAL)


def constants(cx, model, writers=None):
    """Build resident family coefficients and static non-contact stiffness/damping."""
    layout = make_constraint_layout(model)
    if writers is None:
        writers = _writers(layout)

    def load(values, dtype=nl.float32):
        tile = cx.temp(*values.shape, dtype)
        data = np.broadcast_to(values, cx.shapes[tile.slot]).astype(dtype)
        cx.ops.append(('load', tile.slot, data, None))
        cx.instructions['DMA'] += 1
        return tile

    result = {}
    for name, writer in writers.items():
        if name == 'friction':
            result[name] = tuple((field, first, load(values, nl.int32 if field == 'efc_active' else nl.float32))
                                 for field, first, values in writer.constant_blocks(model) if values.size)
        elif name == 'limit_joint':
            result[name] = load(writer.coefficients(model))
        elif name == 'contact_frictionless' and model.nv:
            _, slots, candidates, *_ = writer.tables(model)
            if len(slots) == len(candidates):
                result[name] = load(writer.coefficients(model))
        elif name == 'limit_tendon':
            _, ids, _, bounds, _ = writer.row_table(model)
            columns = (bounds[:, None], model.tendon_margin[ids, None], model.tendon_invweight0[ids, None],
                       model.tendon_solref_lim[ids], model.tendon_solimp_lim[ids])
            result[name] = load(np.concatenate(columns, axis=1))
        elif name == 'equality_joint':
            table = writer.joint_rows(model)
            if len(table.paired):
                derivative = table.coef[1:].T * np.array([2, 3, 4], np.float32)
                result[name] = load(np.concatenate((table.coef.T, derivative), axis=1))
    parameters = {'friction_dof': ('dof_solref', 'dof_solimp'),
                  'friction_tendon': ('tendon_solref_fri', 'tendon_solimp_fri'),
                  'limit_joint': ('jnt_solref', 'jnt_solimp'),
                  'limit_tendon': ('tendon_solref_lim', 'tendon_solimp_lim')}
    coefficients = []
    for family in layout.families:
        if family.name.startswith('contact_'):
            break
        ref, imp = parameters.get(family.name, ('eq_solref', 'eq_solimp'))
        coefficients.extend(_kb(model, getattr(model, ref)[index], getattr(model, imp)[index])
                            for index in layout.efc_id[family.rows])
    if coefficients:
        result['kb'] = load(np.asarray(coefficients, np.float32))
    return result


def _family(cx, model, family, writer, params):
    name = family.name
    start, count = family.rows.start, family.rows.stop - family.rows.start
    original = cx.fields
    cx.fields = original.copy()
    flat = name in ('equality_connect', 'contact_elliptic', 'contact_frictionless')
    if flat or name in ('equality_joint', 'limit_joint', 'limit_tendon'):
        for field in writer.BINDING.writes:
            if field in original:
                cx.fields[field] = original[field].rows(start, count)
    if name == 'contact_frictionless':
        first = int(writer.tables(model)[1][0])
        for field in writer.BINDING.reads:
            if field.startswith('contact_'):
                cx.fields[field] = original[field].rows(first, count)
    if flat and model.nv:
        jac = cx.fields['efc_J']
        cx.fields['efc_J'] = cx.temp(count * model.nv, 1)
    begin = len(cx.ops)
    if name == 'equality_weld':
        writer.emit(cx, model)
    else:
        writer.emit(cx, model, params)
    lower = getattr(writer, 'execute_ops', _conv.execute_ops)
    if name == 'limit_tendon':
        lower = _convex.execute_ops
    elif name == 'contact_frictionless':
        lower = _efc_jac.execute_ops
    cx.ops[begin:] = [('family', lower, tuple(cx.ops[begin:]), None)]
    if flat and model.nv:
        source = cx.fields['efc_J']
        cx.ops.append(('reshape_jac', jac.ref(), source.ref(), None))
        cx.instructions['Vector'] += 1
        cx.release(source)
    cx.fields = original


def _impedance(cx, imp, position, maximum):
    rows = finish._Rows(cx)
    op, choose = rows.op, rows.choose
    minimum = op('ceiling', op('floor', imp.cols(0), .0001), .9999)
    width = imp.cols(2)
    mid = op('ceiling', op('floor', imp.cols(3), .0001), .9999)
    power = op('floor', imp.cols(4), 1.)
    magnitude = op('abs', position)
    distance = op('ceiling', op('mul', magnitude, rows.inverse(op('floor', width, finish.MINVAL))), 1.)
    one = op('fill', mid, 1.)
    upper = op('greater', distance, mid)
    span = choose(upper, op('sub', one, mid), mid)
    offset = choose(upper, op('sub', one, distance), distance)
    base = op('ceiling', op('mul', offset, rows.inverse(span)), 1.)
    safe = op('floor', base, finish.MINVAL)
    logarithm = rows.keep(cx.temp(*base.shape))
    cx.ops.append(('log', logarithm.ref(), safe.ref(), None))
    cx.instructions['Scalar'] += 1
    powered = rows.keep(emit_exp(cx, op('mul', power, logarithm)))
    powered = choose(op('le', power, 1.), base, choose(op('le', base, 0.), op('fill', base, 0.), powered))
    curve = op('mul', span, powered)
    curve = choose(upper, op('sub', one, curve), curve)
    value = op('add', minimum, op('mul', curve, op('sub', maximum, minimum)))
    endpoint = op('le', op('sub', width, magnitude), 0.)
    result = choose(op('le', width, finish.MINVAL), op('scale', op('add', maximum, minimum), .5),
                    choose(endpoint, maximum, value))
    rows.finish(result)
    return result


def _finish(cx, model, start, count, kb):
    fields = {name: cx.fields[name].rows(start, count) for name in BINDING.writes if name in cx.fields}
    rows = finish._Rows(cx)
    op = rows.op
    maximum = op('ceiling', op('floor', fields['efc_solimp'].cols(1), .0001), .9999)
    impedance = rows.keep(_impedance(cx, fields['efc_solimp'], fields['efc_pos_imp'], maximum))
    if kb is None:
        stiffness, damping = finish._coefficients(cx, model, fields['efc_solref'], maximum)
        rows.keep(stiffness)
        rows.keep(damping)
    else:
        stiffness, damping = kb.cols(0), kb.cols(1)
    weight = op('mul', fields['efc_invweight'], op('sub', op('fill', impedance, 1.), impedance))
    resistance = op('floor', op('mul', weight, rows.inverse(impedance)), finish.MINVAL)
    cx.issue('copy', fields['efc_D'], rows.inverse(resistance))
    if model.nv:
        velocity = rows.keep(_matvec.emit_jv(cx, fields['efc_J'], cx.fields['qvel']))
    else:
        velocity = op('fill', impedance, 0.)
    displacement = op('sub', fields['efc_pos'], fields['efc_margin'])
    aref = op('sub', op('mul', op('neg', damping), velocity), op('mul', op('mul', stiffness, impedance), displacement))
    cx.issue('fill', fields['efc_aref'], fields['efc_aref'], 0.)
    cx.issue('copy_if', fields['efc_aref'], aref, fields['efc_active'])
    rows.finish()


def _point_rate(cx, model, obj, site, anchor):
    if site:
        body = int(model.site_bodyid[obj])
        point = cx.fields['site_xpos'].rows(obj, 1)
    else:
        body = obj
        local = constraint_equality_weld._constant(cx, anchor)
        point = _math.emit_mat_vec(cx, cx.fields['xmat'].rows(body, 1), local)
        cx.release(local)
        cx.issue('add', point, point, cx.fields['xpos'].rows(body, 1))
    linear, angular = point_jdot_velocity.emit(cx, model, point, (body,))
    cx.release(angular)
    if not site:
        cx.release(point)
    return linear


def _subtract(cx, start, correction):
    for axis in range(3):
        row = cx.fields['efc_aref'].rows(start + axis, 1)
        active = cx.fields['efc_active'].rows(start + axis, 1)
        value = cx.binary('sub', row, correction.cols(axis))
        cx.issue('copy_if', row, value, active)
        cx.release(value)
    cx.release(correction)


def _jdotv(cx, model, layout):
    for family in layout.families:
        if family.name not in ('equality_connect', 'equality_weld'):
            continue
        weld = family.name == 'equality_weld'
        for start in range(family.rows.start, family.rows.stop, 6 if weld else 3):
            eq = int(layout.efc_id[start])
            site = model.eq_objtype[eq] == ObjType.SITE
            data = model.eq_data[eq]
            first = _point_rate(cx, model, int(model.eq_obj1id[eq]), site, data[3:6] if weld else data[:3])
            second = _point_rate(cx, model, int(model.eq_obj2id[eq]), site, data[:3] if weld else data[3:6])
            cx.issue('sub', first, first, second)
            cx.release(second)
            _subtract(cx, start, first)
            if weld:
                _subtract(cx, start + 3, weld_rotation_jdotv.emit(cx, model, eq))


def emit(cx, model, constants, *, writers=None):
    """Write complete resident rows; no incoming efc field contents are needed."""
    layout = make_constraint_layout(model)
    if writers is None:
        writers = _writers(layout)
    friction_done = False
    for family in layout.families:
        name = family.name
        if name.startswith('friction_'):
            if friction_done:
                continue
            name, friction_done = 'friction', True
        _family(cx, model, family, writers[name], constants.get(name))
    prefix = layout.nefc_max - layout.nc
    scratch = min(15 * layout.nefc_max, (_conv.CAPACITY - cx.live) // (4 * cx.G))
    for first, length in ((0, prefix), (prefix, layout.nc)):
        block = max(1, scratch // max(43, model.nv + (11 if first < prefix else 13)))
        for offset in range(0, length, block):
            count = min(block, length - offset)
            kb = constants['kb'].rows(offset, count) if first < prefix else None
            _finish(cx, model, first + offset, count, kb)
    if model.nv:
        _jdotv(cx, model, layout)


def execute_ops(slots, ops):
    for name, dest, left, right in ops:
        if name == 'load':
            nisa.dma_copy(dst=slots[dest], src=_conv.shared_constant(left))
        elif name == 'family':
            dest(slots, left)
        elif name == 'reshape_jac':
            target = _conv._view(slots, dest)
            nisa.tensor_copy(dst=target, src=_conv._view(slots, left).reshape(target.shape), engine=nisa.vector_engine)
        elif name == 'log':
            nisa.activation(dst=_conv._view(slots, dest), data=_conv._view(slots, left), op=nl.log)
        else:
            finish.execute_ops(slots, ((name, dest, left, right),))


def _build(model, group):
    cx = _matvec.Workspace(group)
    layout = make_constraint_layout(model)
    count, nv = layout.nefc_max, model.nv
    working = group * (4 * count * (nv + 22) + 16 * nv * nv + 40 * nv)
    if working > _conv.CAPACITY:
        raise _conv.CapacityError(f'nv={nv}, nefc_max={count}, W={working} bytes/partition, '
                                  f'available={_conv.CAPACITY}; use max_contact_points to reduce contact slots')
    if not count:
        @nki.jit
        def empty(time):
            return time

        return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, 0,
                            empty, ((128, group),), input_names=('time',), output_names=('time',))
    writers = _writers(layout)
    needed = {'qvel'}
    for writer in writers.values():
        needed.update(writer.BINDING.reads)
    contacts = make_contact_layout(model).ncon_max
    sizes = ((nv, 1), (model.nq, 1), (model.nbody, 3), (model.nbody, 9), (model.nbody, 4),
             (model.neq, 1), (model.nsite, 3), (nv, 6), (model.nbody, 3), (model.ntendon, 1), (model.ntendon, nv),
             *((contacts, width) for width in (1, 3, 9, 2, 1, 1, 5, 2, 2, 5)))
    shapes_by_name = dict(zip(BINDING.reads[:len(sizes)], sizes, strict=True))
    if nv and ('equality_connect' in writers or 'equality_weld' in writers):
        shapes_by_name.update(cvel=(model.nbody, 6), cdof_dot=(nv, 6))
        needed.update(('cvel', 'cdof_dot'))
    for name, shape in shapes_by_name.items():
        if name in needed and all(shape):
            dtype = nl.int32 if name in ('eq_active', 'contact_geom', 'contact_cand') else nl.float32
            cx.fields[name] = cx.temp(*shape, dtype)
    inputs = tuple(cx.fields)
    widths = {'efc_J': nv, 'efc_solref': 2, 'efc_solimp': 5}
    outputs = tuple(name for name in BINDING.writes if widths.get(name, 1))
    for name in outputs:
        cx.fields[name] = cx.temp(count, widths.get(name, 1), nl.int32 if name == 'efc_active' else nl.float32)
    emit(cx, model, constants(cx, model, writers), writers=writers)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    destinations = tuple(cx.fields[name].slot for name in outputs)
    cx.instructions['DMA'] += len(inputs) + len(outputs)
    try:
        slot_bytes, offsets, _identity = hessian_matrix_engine.slot_allocation(cx)
    except _conv.CapacityError as error:
        rows = ', '.join(f'{family.name} {family.rows.stop - family.rows.start}' for family in layout.families)
        raise _conv.CapacityError(f'constraint_assemble: {error}; nv={nv}, nefc_max={count} constraint rows '
                                  f'({rows}), {contacts} contact slots, G={group}; use max_contact_points to '
                                  f'reduce contact slots') from None
    peak = max(slot_bytes, working)

    @nki.jit
    def kernel(arg0, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None,
               arg8=None, arg9=None, arg10=None, arg11=None, arg12=None, arg13=None, arg14=None,
               arg15=None, arg16=None, arg17=None, arg18=None, arg19=None, arg20=None, arg21=None, arg22=None):
        assert peak <= nl.tile_size.sbuf_fmax_bytes
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12,
                arg13, arg14, arg15, arg16, arg17, arg18, arg19, arg20, arg21, arg22)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf,
                            address=None if offsets is None else (0, offsets[index]))
                 for index, shape in enumerate(shapes)]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, ops)
        results = []
        for slot in destinations:
            result = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, slot_bytes,
                        kernel, shapes[:len(inputs)], dtypes[:len(inputs)], input_names=inputs, output_names=outputs)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
