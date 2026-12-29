"""Runtime cycle selection and ordered point-joint recovery in one device launch."""

from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.constraint.maximal.maximal_loop_step.static import BINDING, STATE, layout
from neuron_sim.constraint.maximal.maximal_loop_velocity import kernel as speed
from neuron_sim.constraint.maximal.maximal_position_projection import kernel as pose
from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv


def _difference(cx, left, right):
    delta = cx.binary('sub', left, right)
    cx.issue('abs', delta, delta)
    return delta


def _cycles(cx, ends, order):
    """XOR root paths on union; mark the whole path when a chord closes it."""
    fields = cx.fields
    count = len(ends)
    bodies = sorted({body for pair in ends for body in pair})
    roots = {body: cx.temp(1, 1) for body in bodies}
    paths = {body: cx.temp(count, 1) for body in bodies}
    for index, body in enumerate(bodies):
        cx.issue('fill', roots[body], roots[body], float(index))
        cx.issue('fill', paths[body], paths[body], 0.)
    active = cx.temp(count, 1)
    cx.issue('fill', active, active, 0.)
    for link, (left, right) in enumerate(ends):
        enabled = cx.binary('copy', fields['enabled'].rows(order[link], 1))
        gap = _difference(cx, roots[left], roots[right])
        same = cx.binary('lt', gap, .5)
        closing = cx.binary('mul', enabled, same)
        cx.issue('copy', fields['closure'].rows(order[link], 1), closing)
        route = _difference(cx, paths[left], paths[right])
        cx.issue('fill', route.rows(link, 1), route.rows(link, 1), 1.)
        cycle = cx.binary('mul_rows', route, closing)
        cx.issue('copy_if', active, cycle, cycle)
        _math._release(cx, cycle, same, gap)
        if link + 1 < count:
            merge = cx.binary('sub', enabled, closing)
            old = cx.binary('copy', roots[right])
            for body in bodies:
                if body == left:
                    continue
                distance = _difference(cx, roots[body], old)
                member = cx.binary('lt', distance, .5)
                cx.issue('mul', member, member, merge)
                cx.issue('copy_if', roots[body], roots[left], member)
                toggle = cx.binary('mul_rows', route, member)
                cx.issue('sub', paths[body], paths[body], toggle)
                cx.issue('abs', paths[body], paths[body])
                _math._release(cx, distance, member, toggle)
            _math._release(cx, merge, old)
        _math._release(cx, enabled, closing, route)
    _math._release(cx, *roots.values(), *paths.values())
    _conv.scatter_static(cx, fields['active'], order, active)
    return active


def _masked(cx, values, valid):
    result = cx.binary('fill', values, 0.)
    for col in range(values.shape[1]):
        cx.issue('copy_if', result.cols(col), values.cols(col), valid)
    return result


def _response(cx, ends, order, anchors, valid):
    fields = cx.fields
    rotation = _math.emit_quat_to_mat(cx, fields['xquat'])
    world = pose._sandwich(cx, rotation, fields['inv_inertia'])
    cx.release(rotation)
    for link, pair in enumerate(ends):
        quat = _conv.gather_static(cx, fields['xquat'], pair)
        inertia = _conv.gather_static(cx, world, pair)
        mass = _conv.gather_static(cx, fields['inv_mass'], pair)
        arm = _math.emit_rotate(cx, anchors.rows(2 * link, 2), quat)
        matrix, scale = pose._response(cx, arm, inertia, mass)
        target = fields['response'].rows(order[link], 1)
        positive = cx.binary('fill', scale, 0.)
        cx.issue('fill', target, target, 0.)
        for col in range(9):
            entry = matrix.rows(col // 3, 1).cols(col % 3)
            cx.issue('copy_if', target.cols(col), entry, valid.rows(link, 1))
        zero = cx.binary('fill', scale, 0.)
        for axis in range(3):
            flag = cx.binary('greater', target.cols(4 * axis), zero)
            cx.issue('copy_if', positive, flag, flag)
            cx.release(flag)
        cx.issue('lt', fields['no_response'].rows(order[link], 1), positive, .5)
        _math._release(cx, quat, inertia, mass, arm, matrix, scale, positive, zero)
    cx.release(world)


def emit(cx, model, constants):
    """Update resident state and history, borrowing all read-only exchange fields."""
    if not model.nlink:
        return
    exchange = cx.fields
    fields = exchange.copy()
    count = model.nlink
    order = tuple(map(int, np.argsort(model.joint_id)))
    ends = tuple(tuple(map(int, model.body_id[slot])) for slot in order)
    valid = _cycles(cx, ends, order)
    for name, start in (('history_id', 0), ('history_body_id', 1)):
        target = fields[name]
        cx.issue('fill', target, target, -1)
        for col in range(target.shape[1]):
            cx.issue('copy_if', target.cols(col), constants.cols(start + col), fields['active'])

    support = cx.temp(model.nbody, 1, nl.int32)
    cx.issue('copy', support, fields['fixed'])
    cx.issue('copy_if', support, fields['kinematic'], fields['kinematic'])
    free = cx.binary('lt', support, .5)
    for name in ('inv_mass', 'inv_inertia'):
        fields[name] = _masked(cx, fields[name], free)
    _math._release(cx, free, support)
    ordered = _conv.gather_static(cx, fields['local_anchor'], order)
    anchors = _masked(cx, ordered, valid)
    cx.release(ordered)
    pairs = cx.temp(count * 2, 3)
    for link in range(count):
        for side in range(2):
            cx.issue('copy', pairs.rows(2 * link + side, 1), anchors.rows(link, 1).cols(3 * side, 3))
    initial = fields['xpos']
    fields['xpos'] = cx.binary('copy', initial)
    residual = cx.temp(count, 3)
    cx.fields = dict(fields, local_anchor=pairs, valid=valid, residual=residual)
    for step in range(model.position_iterations + 1):
        pose.emit(cx, ends, int(step > 0))
        masked = _masked(cx, residual, valid)
        _conv.scatter_static(cx, fields['position_history'].rows(step * count, count), order, masked)
        cx.release(masked)
    cx.fields = fields
    changed = _difference(cx, fields['xpos'], initial)
    cx.issue('copy_if', initial, fields['xpos'], changed)
    _math._release(cx, fields['xpos'], changed, residual)
    fields['xpos'] = initial
    _response(cx, ends, order, pairs, valid)
    cx.release(pairs)
    total = fields['impulse']
    cx.issue('fill', total, total, 0.)
    for step in range(model.velocity_iterations + 1):
        linear, angular, impulse, residual = speed.emit(
            cx, fields['xquat'], fields['velocity'], fields['omega'], fields['inv_mass'],
            fields['inv_inertia'], anchors, valid, ends, int(step > 0))
        cx.issue('copy', fields['velocity'], linear)
        cx.issue('copy', fields['omega'], angular)
        for link, slot in enumerate(order):
            target = total.rows(slot, 1)
            cx.issue('add', target, target, impulse.rows(link, 1))
        _conv.scatter_static(cx, fields['velocity_history'].rows(step * count, count), order, residual)
        _math._release(cx, linear, angular, impulse, residual)
    _math._release(cx, anchors, valid, fields['inv_mass'], fields['inv_inertia'])
    cx.fields = exchange


def build(m, G=1):
    cx = _conv.Context(G)
    inputs = BINDING.reads if m.nlink else STATE
    outputs = BINDING.writes if m.nlink else STATE
    sizes = {spec.name: (shape[1:], spec.kind) for spec, shape, _ in layout(m, 1, np.float32)}
    for name in dict.fromkeys(inputs + outputs):
        tail, kind = sizes[name]
        rows, width = tail[0], prod(tail[1:])
        if name in ('position_history', 'velocity_history'):
            rows, width = rows * m.nlink, 3
        cx.fields[name] = cx.temp(rows, width, nl.float32 if kind == 'real' else nl.int32)
    constants = ()
    if m.nlink:
        ids = np.concatenate((m.joint_id[:, None], m.body_id), axis=1)
        table = cx.temp(m.nlink, 3, nl.int32)
        constants = ((table.slot, np.broadcast_to(ids, cx.shapes[table.slot]).copy()),)
        emit(cx, m, table)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = tuple(cx.fields[name].slot for name in outputs)
    cx.instructions['DMA'] = len(inputs) + len(constants) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, velocity, omega, inv_mass=None, inv_inertia=None, fixed=None, kinematic=None,
               local_anchor=None, enabled=None):
        args = (xpos, xquat, velocity, omega, inv_mass, inv_inertia, fixed, kinematic, local_anchor, enabled)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(args[:len(inputs)]):
            nisa.dma_copy(dst=slots[index], src=source)
        for index, values in constants:
            nisa.dma_copy(dst=slots[index], src=_conv.shared_constant(values))
        _chol.execute_ops(slots, ops)
        result = []
        for index in targets:
            field = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=slots[index])
            result.append(field)
        return tuple(result)

    dtypes = tuple(np.float32 if sizes[name][1] == 'real' else np.int32 for name in inputs)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], dtypes, inputs, outputs)
