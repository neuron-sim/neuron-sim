"""Resident CONTACT readout with stable, per-environment slot selection."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.sensors.core.sensor import kernel as _sensor
from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.sensors.contact.sensor_contact.static import BINDING, RECORD_SIZE, groups, mesh_planes
from neuron_sim.types import ConeType, DisableBit, GeomType


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        target = _conv._view(slots, dest)
        source = _conv._view(slots, left)
        if op == 'lookup':
            indices = _conv._view(slots, right)
            for group in range(target.shape[1]):
                nisa.nc_n_gather(dst=target[:, group, :, 0], data=source[:, group, 0, :],
                                 indices=indices[:, group, :, 0].view(nl.uint32))
        elif op == 'repeat_slot':
            nisa.tensor_copy(dst=target, src=source.broadcast(2, target.shape[2]), engine=nisa.vector_engine)
        elif op == 'equal_id':
            nisa.tensor_scalar(dst=target, data=source, op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op in ('equal_best', 'equal_geom'):
            best = _conv._view(slots, right)
            if op == 'equal_best':
                best = best.broadcast(2, source.shape[2])
            nisa.tensor_tensor(dst=target, data1=source, data2=best, op=nl.equal, engine=nisa.vector_engine)
        elif op in ('slot_sum', 'slot_min'):
            func = nl.add if op == 'slot_sum' else nl.min
            nisa.tensor_reduce(dst=target, data=source, op=func, axis=(2, 3), engine=nisa.vector_engine)
        elif op == 'prefix':
            ones = _conv._view(slots, right)
            for group in range(target.shape[1]):
                nisa.tensor_tensor_scan(dst=target[:, group, :, 0], data0=ones[:, group, :, 0],
                                        data1=source[:, group, :, 0], initial=0., op0=nl.multiply, op1=nl.add)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _op(cx, op, dest, source, right=None):
    cx.ops.append((op, dest.ref(), source.ref(), right.ref() if isinstance(right, _conv.Tile) else right))
    cx.instructions['Vector'] += cx.G if op == 'prefix' else 1
    return dest


def _repeat(cx, source, count):
    return _op(cx, 'repeat_slot', cx.temp(count, source.shape[1]), source)


def _filled(cx, count, width=1, value=0.):
    tile = cx.temp(count, width)
    cx.issue('fill', tile, tile, value)
    return tile


def _equal(cx, source, value):
    return _op(cx, 'equal_id', cx.temp(*source.shape), source, int(value))


def _decode_ten_rows(cx, addresses, friction):
    local = cx.temp(len(addresses), 6)
    rows = cx.fields['efc_force']
    normal = local.cols(0)
    pairs = []
    for axis in range(5):
        plus = _conv.gather_static(cx, rows, addresses + 2 * axis)
        minus = _conv.gather_static(cx, rows, addresses + 2 * axis + 1)
        if axis < 4:
            pairs.append(cx.binary('add', plus, minus))
        else:
            cx.issue('add', normal, pairs[0], pairs[1])
            cx.issue('add', pairs[2], pairs[2], pairs[3])
            cx.issue('add', normal, normal, pairs[2])
            _math._release(cx, *pairs)
            cx.issue('add', normal, normal, plus)
            cx.issue('add', normal, normal, minus)
        cx.issue('sub', plus, plus, minus)
        cx.issue('mul', local.cols(axis + 1), plus, friction.cols(axis))
        _math._release(cx, plus, minus)
    return local


def _force(cx, model, dims):
    address = make_constraint_layout(model).contact_efc_address
    result = _filled(cx, len(dims), 6)
    for dim in np.unique(dims):
        slots = np.flatnonzero((dims == dim) & (address >= 0))
        if not slots.size:
            continue
        friction = _conv.gather_static(cx, cx.fields['contact_friction'], slots)
        pyramid = model.opt.cone == ConeType.PYRAMIDAL
        if pyramid and dim == 6:
            local = _decode_ten_rows(cx, address[slots], friction)
        else:
            local = rne_postconstraint._decode(cx, address[slots], int(dim), pyramid, friction)
        active = _conv.gather_static(cx, cx.fields['efc_active'], address[slots])
        for axis in range(6):
            component = cx.select(active, local.cols(axis), 0.)
            _conv.scatter_static(cx, result.cols(axis), slots, component)
            cx.release(component)
        _math._release(cx, active, friction, local)
    return result


def _velocity(cx, model, geom):
    fields = cx.fields
    count = fields['contact_cand'].shape[0]
    relative = _filled(cx, count, 6)
    for side in range(2):
        motion = _filled(cx, count, 6)
        center = _filled(cx, count, 3)
        for index in np.unique(geom):
            body = int(model.geom_bodyid[index])
            mask = _equal(cx, fields['contact_geom'].cols(side), index)
            for target, name, row in ((motion, 'cvel', body), (center, 'subtree_com', int(model.body_rootid[body]))):
                value = _repeat(cx, fields[name].rows(row, 1), count)
                for axis in range(target.shape[1]):
                    cx.issue('copy_if', target.cols(axis), value.cols(axis), mask)
                cx.release(value)
            cx.release(mask)
        cx.issue('sub', center, fields['contact_pos'], center)
        shift = _math.emit_cross(cx, motion.cols(0, 3), center)
        cx.issue('add', motion.cols(3, 3), motion.cols(3, 3), shift)
        cx.issue('add' if side else 'sub', relative, relative, motion)
        _math._release(cx, motion, center, shift)
    result = tuple(_math.emit_mat_vec(cx, fields['contact_frame'], relative.cols(start, 3)) for start in (3, 0))
    cx.release(relative)
    return result


def _mesh(cx, model, site, point, mask):
    mesh = model.site_dataid[site]
    if mesh < 0 or not model.mesh_polynum[mesh]:
        cx.issue('fill', mask, mask, 0.)
        return
    quat = cx.temp(point.shape[0], 4)
    for axis, value in enumerate(model.mesh_quat[mesh]):
        cx.issue('fill', quat.cols(axis), quat.cols(axis), float(value))
    rotation = _math.emit_quat_to_mat(cx, quat)
    for axis, value in enumerate(model.mesh_pos[mesh]):
        cx.issue('offset', point.cols(axis), point.cols(axis), -float(value))
    local = _math.emit_mat_t_vec(cx, rotation, point)
    _math._release(cx, quat, rotation)
    for normal, bound in zip(*mesh_planes(model, mesh), strict=True):
        distance = _filled(cx, point.shape[0])
        for axis, value in enumerate(normal):
            term = cx.binary('scale', local.cols(axis), float(value))
            cx.issue('add', distance, distance, term)
            cx.release(term)
        cx.issue('le', distance, distance, float(bound))
        cx.issue('mul', mask, mask, distance)
        cx.release(distance)
    cx.issue('copy', point, local)
    cx.release(local)


def _volume(cx, model, site, mask):
    kind, size = model.site_type[site], model.site_size[site]
    count = mask.shape[0]
    local = _repeat(cx, cx.fields['site_xpos'].rows(site, 1), count)
    cx.issue('sub', local, cx.fields['contact_pos'], local)
    if kind != GeomType.SPHERE:
        rotation = _repeat(cx, cx.fields['site_xmat'].rows(site, 1), count)
        rotated = _math.emit_mat_t_vec(cx, rotation, local)
        _math._release(cx, rotation, local)
        local = rotated
    if kind == GeomType.PLANE:
        inside = cx.binary('lt', local.cols(2), 0.)
    elif kind in (GeomType.MESH, GeomType.BOX):
        if kind == GeomType.MESH:
            _mesh(cx, model, site, local, mask)
        absolute = cx.binary('abs', local)
        for axis in range(3):
            test = absolute.cols(axis)
            cx.issue('le' if kind == GeomType.MESH else 'lt', test, test, float(size[axis]))
            cx.issue('mul', mask, mask, test)
        _math._release(cx, absolute, local)
        return
    else:
        height = local.cols(2)
        if kind in (GeomType.CAPSULE, GeomType.CYLINDER):
            cx.issue('abs', height, height)
            if kind == GeomType.CYLINDER:
                test = cx.binary('lt', height, float(size[1]))
                cx.issue('mul', mask, mask, test)
                cx.issue('fill', height, height, 0.)
                cx.release(test)
            else:
                cx.issue('offset', height, height, -float(size[1]))
                positive = cx.binary('ge', height, 0.)
                cx.issue('mul', height, height, positive)
                cx.release(positive)
        elif kind not in (GeomType.SPHERE, GeomType.ELLIPSOID):
            raise NotImplementedError(f'CONTACT site type {kind}')
        cx.issue('mul', local, local, local)
        bound = float(size[0] ** 2)
        if kind == GeomType.ELLIPSOID:
            for axis in range(3):
                cx.issue('scale', local.cols(axis), local.cols(axis), float(1 / size[axis] ** 2))
            bound = 1.
        inside = cx.temp(count, 1)
        cx.issue('sum_cols', inside, local)
        cx.issue('lt', inside, inside, bound)
    cx.issue('mul', mask, mask, inside)
    _math._release(cx, inside, local)


def _lookup(cx, row, indices):
    result = cx.temp(*indices.shape)
    cx.ops.append(('lookup', result.ref(), row.ref(), indices.ref()))
    cx.instructions['GpSimd'] += cx.G
    return result


def _candidate_indices(cx, metadata):
    candidate = cx.fields['contact_cand']
    valid = cx.binary('ge', candidate, 0)
    indices = cx.temp(*candidate.shape, nl.int32)
    cx.issue('fill', indices, indices, 0)
    cx.issue('copy_if', indices, candidate, valid)
    forward = _lookup(cx, metadata.rows(0, 1), indices)
    _op(cx, 'equal_geom', forward, forward, cx.fields['contact_geom'].cols(0))
    return indices, valid, forward


def _match(cx, model, rows, spec, indices, valid, forward):
    mask = _lookup(cx, rows.rows(0, 1), indices)
    sign = _lookup(cx, rows.rows(1, 1), indices)
    regular = _lookup(cx, rows.rows(2, 1), indices)
    cx.issue('copy_if', sign, regular, forward)
    cx.release(regular)
    cx.issue('scale', sign, sign, 2.)
    cx.issue('offset', sign, sign, -1.)
    cx.issue('mul', mask, mask, valid)
    if spec.site >= 0:
        _volume(cx, model, int(spec.site), mask)
    return mask, sign


def _prefix(cx, mask):
    ones = _filled(cx, mask.shape[0], value=1.)
    result = _op(cx, 'prefix', cx.temp(*mask.shape), mask, ones)
    cx.release(ones)
    return result


def _choices(cx, mask, key, num):
    if key is None:
        ranks = _prefix(cx, mask)
    for rank in range(1, min(num, mask.shape[0]) + 1):
        if key is None:
            selected = _equal(cx, ranks, rank)
            cx.issue('mul', selected, selected, mask)
        else:
            scores = cx.select(mask, key, float('inf'))
            best = _op(cx, 'slot_min', cx.temp(1, 1), scores)
            _op(cx, 'equal_best', scores, key, best)
            cx.issue('mul', scores, scores, mask)
            tied = _prefix(cx, scores)
            selected = _equal(cx, tied, 1)
            cx.issue('mul', selected, selected, scores)
            cx.issue('sub', mask, mask, selected)
            _math._release(cx, scores, best, tied)
        yield selected
        cx.release(selected)
    if key is None:
        cx.release(ranks)


def _net(cx, mask, sign, wrench, found, output):
    count = mask.shape[0]
    pos, frame = cx.fields['contact_pos'], cx.fields['contact_frame']
    local = cx.temp(count, 6)
    for axis in range(6):
        value = cx.select(mask, wrench.cols(axis), 0.)
        cx.issue('mul', local.cols(axis), value, sign)
        cx.release(value)
    squared = _math.emit_dot3(cx, local, local)
    zero = _filled(cx, count)
    positive = cx.binary('greater', squared, zero)
    safe = cx.select(positive, squared, 1.)
    weight = emit_rsqrt(cx, safe)
    cx.issue('mul', weight, squared, weight)
    _math._release(cx, squared, positive, safe, zero)
    total = _op(cx, 'slot_sum', cx.temp(1, 1), weight)
    small = cx.binary('lt', total, 1e-15)
    floor = _filled(cx, 1, value=1e-15)
    cx.issue('copy_if', total, floor, small)
    inverse = emit_recip(cx, total)
    _math._release(cx, total, small, floor)
    point = output.rows(8, 3)
    for axis in range(3):
        term = cx.select(mask, pos.cols(axis), 0.)
        cx.issue('mul', term, term, weight)
        center = _op(cx, 'slot_sum', point.rows(axis, 1), term)
        cx.issue('mul', center, center, inverse)
        cx.release(term)
    _math._release(cx, weight, inverse)
    force = _math.emit_mat_t_vec(cx, frame, local.cols(0, 3))
    torque = _math.emit_mat_t_vec(cx, frame, local.cols(3, 3))
    arm = cx.temp(count, 3)
    for axis in range(3):
        _op(cx, 'repeat_slot', arm.cols(axis), point.rows(axis, 1))
    cx.issue('sub', arm, pos, arm)
    moment = _math.emit_cross(cx, arm, force)
    cx.issue('add', torque, torque, moment)
    for start, vector in ((1, force), (4, torque)):
        for axis in range(3):
            term = cx.select(mask, vector.cols(axis), 0.)
            _op(cx, 'slot_sum', output.rows(start + axis, 1), term)
            cx.release(term)
    cx.issue('copy', output.rows(0, 1), found)
    for index in (11, 15):
        cx.issue('ge', output.rows(index, 1), found, 1.)
    _math._release(cx, local, arm, force, torque, moment)


def _pack(cx, spec, mask, sign, key, columns, output):
    found = _op(cx, 'slot_sum', cx.temp(1, 1), mask)
    if spec.reduction == 3:
        _net(cx, mask, sign, columns[1], found, output)
    else:
        sources = {start + axis: tile.cols(axis) for start, tile in columns.items() for axis in range(tile.shape[1])}
        for rank, selected in enumerate(_choices(cx, mask, key, spec.num)):
            start = rank * RECORD_SIZE
            for col in np.unique(spec.source[(spec.source // RECORD_SIZE) == rank] % RECORD_SIZE):
                dest = output.rows(start + int(col), 1)
                if col == 0:
                    active = cx.binary('ge', found, rank + 1)
                    cx.issue('mul', dest, active, found)
                    cx.release(active)
                else:
                    value = cx.select(selected, sources[col], 0.)
                    if col in (3, 6, 19, 22) or 11 <= col < 17:
                        cx.issue('mul', value, value, sign)
                    _op(cx, 'slot_sum', dest, value)
                    cx.release(value)
    cx.release(found)


def emit(cx, model, constants):
    layout = table(model, BINDING.sensor_types)
    if model.opt.disableflags & DisableBit.SENSOR or not layout.address.size:
        return
    if model.nflex:
        raise NotImplementedError('CONTACT flex contacts')
    dims = make_contact_layout(model).contact_dim
    values = _filled(cx, len(layout.address))
    if dims.size:
        geom, specs, velocity, force = groups(model, layout)
        columns = {7: cx.fields['contact_dist'], 8: cx.fields['contact_pos'], 11: cx.fields['contact_frame'].cols(0, 6)}
        if velocity:
            columns[17], columns[20] = _velocity(cx, model, geom)
        if force:
            columns[1] = _force(cx, model, dims)
        keys = {0: None, 1: columns[7], 3: None}
        if any(spec.reduction == 2 for spec in specs):
            keys[2] = _math.emit_dot3(cx, columns[1], columns[1])
            cx.issue('neg', keys[2], keys[2])
        metadata = constants['candidates']
        indices, valid, forward = _candidate_indices(cx, metadata)
        for index, spec in enumerate(specs):
            rows = metadata.rows(1 + 3 * index, 3)
            mask, sign = _match(cx, model, rows, spec, indices, valid, forward)
            packed = _filled(cx, spec.num * RECORD_SIZE)
            _pack(cx, spec, mask, sign, keys[spec.reduction], columns, packed)
            gathered = _conv.gather_static(cx, packed, spec.source)
            _conv.scatter_static(cx, values, spec.destination, gathered)
            _math._release(cx, packed, gathered, mask, sign)
        _math._release(cx, indices, valid, forward)
        for start in (1, 17, 20):
            if start in columns:
                cx.release(columns[start])
        if 2 in keys:
            cx.release(keys[2])
    _sensor.emit_put(cx, layout, values)
    cx.release(values)


def candidate_table(model):
    """Rows: first geometry, then [eligibility, reverse, regular] per group."""
    layout = table(model, BINDING.sensor_types)
    if not layout.address.size or model.opt.disableflags & DisableBit.SENSOR:
        return None
    geom, specs, _, _ = groups(model, layout)
    rows = [geom[:, 0]]
    for spec in specs:
        rows.extend((spec.regular | spec.reverse, spec.reverse, spec.regular))
    return np.stack(rows).astype(np.float32)


def _build(model, group):
    cx = _conv.Context(group)
    metadata = candidate_table(model)
    count = make_contact_layout(model).ncon_max if metadata is not None else 0
    needed = {'sensordata'}
    if count:
        _, specs, velocity, force = groups(model, table(model, BINDING.sensor_types))
        needed.update(('contact_cand', 'contact_geom', 'contact_dist', 'contact_pos', 'contact_frame'))
        if any(spec.site >= 0 for spec in specs):
            needed.update(('site_xpos', 'site_xmat'))
        if velocity:
            needed.update(('cvel', 'subtree_com'))
        if force:
            needed.update(('contact_friction', 'efc_active', 'efc_force'))
    rows = make_constraint_layout(model).nefc_max if 'efc_force' in needed else 0
    sizes = ((model.nsensordata, 1), (count, 1), (count, 2), (count, 1), (count, 3), (count, 9), (count, 5),
             (rows, 1), (rows, 1), (model.nsite, 3), (model.nsite, 9), (model.nbody, 6), (model.nbody, 3))
    types = []
    for name, (length, width) in zip(BINDING.reads, sizes, strict=True):
        if length and name in needed:
            integer = name in ('contact_cand', 'contact_geom', 'efc_active')
            cx.fields[name] = cx.temp(length, width, nl.int32 if integer else nl.float32)
            types.append(np.int32 if integer else np.float32)
    inputs = tuple(cx.fields)
    constants = {}
    if count:
        constants['candidates'] = cx.temp(*metadata.shape)
        coefficients = np.broadcast_to(metadata, cx.shapes[constants['candidates'].slot]).copy()
        cx.instructions['DMA'] += 1
    else:
        coefficients = None
    emit(cx, model, constants)
    output = cx.fields['sensordata'].slot if model.nsensordata else _filled(cx, 1).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + 1

    @nki.jit
    def contact(data=None, candidate=None, geom=None, dist=None, pos=None, frame=None, friction=None,
                active=None, force=None, site_pos=None, site_mat=None, velocity=None, center=None):
        args = (data, candidate, geom, dist, pos, frame, friction, active, force, site_pos, site_mat, velocity, center)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        if coefficients is not None:
            nisa.dma_copy(dst=slots[len(inputs)], src=_conv.shared_constant(coefficients))
        execute_ops(slots, ops)
        result = nl.ndarray(shapes[output], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output])
        return result

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        contact, shapes[:len(inputs)], tuple(types), input_names=inputs,
                        output_names=BINDING.writes if model.nsensordata else ('_empty',))


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
