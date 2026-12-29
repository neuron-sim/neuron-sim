"""Resident and cyclic point joints share ordered device sweeps and independent loop state."""

from dataclasses import replace
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.constraint.maximal.maximal_loop_step import kernel as loop
from neuron_sim.constraint.maximal.maximal_loop_step.static import STATE
from neuron_sim.constraint.maximal.maximal_loop_velocity import kernel as speed
from neuron_sim.constraint.maximal.maximal_position_projection import kernel as pose
from neuron_sim.constraint.maximal.supported_loop_step.static import BINDING, layout, loop_model
from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv


def build_resident(model, G=1):
    """The extension launcher already declares every loop port in its field table."""
    from neuron_sim.constraint.maximal import closed_loop_resident

    plan = closed_loop_resident.plan(model, G=G)
    return replace(plan, steps=tuple(replace(stage, auxiliary={}) for stage in plan.steps))


def _record(cx, history, order, values, advance):
    count = len(order)
    offset = history.shape[0] - count
    if advance:
        shifted = cx.binary('copy', history.rows(count, offset))
        cx.issue('copy', history.rows(0, offset), shifted)
        cx.release(shifted)
    elif offset:
        cx.issue('fill', history, history, 0.)
    _conv.scatter_static(cx, history.rows(offset, count), order, values)


def _rounds(cx, iterations, sweep):
    sweep(0)
    start = len(cx.ops)
    if iterations:
        before = cx.instructions.copy()
        sweep(1)
        for engine, count in before.items():
            cx.instructions[engine] += (iterations - 1) * (cx.instructions[engine] - count)
    return start, len(cx.ops)


def emit(cx, model, constants):
    """Update resident state and history, borrowing all read-only exchange fields."""
    if not model.nlink:
        return 0, 0, 0, 0
    exchange = cx.fields
    fields = {name.removeprefix('loop_'): tile for name, tile in exchange.items()}
    count = model.nlink
    order = tuple(map(int, np.argsort(model.joint_id)))
    ends = tuple(tuple(map(int, model.body_id[slot])) for slot in order)
    cx.fields = dict(fields, active=fields['cycle'])
    valid = loop._cycles(cx, ends, order)
    resident = cx.binary('mul', fields['enabled'], fields['resident'])
    cx.issue('copy', fields['active'], fields['cycle'])
    cx.issue('copy_if', fields['active'], fields['enabled'], resident)
    cx.release(resident)
    for link, slot in enumerate(order):
        cx.issue('copy', valid.rows(link, 1), fields['active'].rows(slot, 1))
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
        fields[name] = loop._masked(cx, fields[name], free)
    _math._release(cx, free, support)
    ordered = _conv.gather_static(cx, fields['local_anchor'], order)
    anchors = loop._masked(cx, ordered, valid)
    cx.release(ordered)
    pairs = cx.temp(count * 2, 3)
    for link in range(count):
        for side in range(2):
            cx.issue('copy', pairs.rows(2 * link + side, 1), anchors.rows(link, 1).cols(3 * side, 3))
    initial = fields['xpos']
    fields['xpos'] = cx.binary('copy', initial)
    residual = cx.temp(count, 3)
    cx.fields = dict(fields, local_anchor=pairs, valid=valid, residual=residual)

    def position(step):
        pose.emit(cx, ends, step)
        masked = loop._masked(cx, residual, valid)
        _record(cx, fields['position_history'], order, masked, step)
        cx.release(masked)

    first = _rounds(cx, model.position_iterations, position)
    cx.fields = fields
    changed = loop._difference(cx, fields['xpos'], initial)
    cx.issue('copy_if', initial, fields['xpos'], changed)
    _math._release(cx, fields['xpos'], changed, residual)
    fields['xpos'] = initial
    loop._response(cx, ends, order, pairs, valid)
    cx.release(pairs)
    total = fields['impulse']
    cx.issue('fill', total, total, 0.)

    def velocity(step):
        linear, angular, impulse, residual = speed.emit(
            cx, fields['xquat'], fields['velocity'], fields['omega'], fields['inv_mass'],
            fields['inv_inertia'], anchors, valid, ends, step)
        cx.issue('copy', fields['velocity'], linear)
        cx.issue('copy', fields['omega'], angular)
        for link, slot in enumerate(order):
            target = total.rows(slot, 1)
            cx.issue('add', target, target, impulse.rows(link, 1))
        _record(cx, fields['velocity_history'], order, residual, step)
        _math._release(cx, linear, angular, impulse, residual)

    second = _rounds(cx, model.velocity_iterations, velocity)
    _math._release(cx, anchors, valid, fields['inv_mass'], fields['inv_inertia'])
    cx.fields = exchange
    return *first, *second


def build(m, G=1):
    m = loop_model(m)
    state = tuple('loop_' + name for name in STATE)
    cx = _conv.Context(G)
    inputs = BINDING.reads if m.nlink else state
    outputs = BINDING.writes if m.nlink else state
    sizes = {spec.name: (shape[1:], spec.kind) for spec, shape, _ in layout(m, 1, np.float32)}
    for name in dict.fromkeys(inputs + outputs):
        tail, kind = sizes[name]
        rows, width = tail[0], prod(tail[1:])
        if name in ('loop_position_history', 'loop_velocity_history'):
            rows, width = rows * m.nlink, 3
        cx.fields[name] = cx.temp(rows, width, nl.float32 if kind == 'real' else nl.int32)
    constants = ()
    table = None
    if m.nlink:
        ids = np.concatenate((m.joint_id[:, None], m.body_id), axis=1)
        table = cx.temp(m.nlink, 3, nl.int32)
        constants = ((table.slot, np.broadcast_to(ids, cx.shapes[table.slot]).copy()),)
    pos, middle, vel, final = emit(cx, m, table)
    position_count, velocity_count = (int(m.position_iterations), int(m.velocity_iterations)) if m.nlink else (0, 0)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = tuple(cx.fields[name].slot for name in outputs)
    cx.instructions['DMA'] = len(inputs) + len(constants) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, velocity, omega, inv_mass=None, inv_inertia=None, fixed=None, kinematic=None,
               local_anchor=None, enabled=None, resident=None):
        args = (xpos, xquat, velocity, omega, inv_mass, inv_inertia, fixed, kinematic, local_anchor, enabled, resident)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(args[:len(inputs)]):
            nisa.dma_copy(dst=slots[index], src=source)
        for index, values in constants:
            nisa.dma_copy(dst=slots[index], src=_conv.shared_constant(values))
        _chol.execute_ops(slots, ops[:pos])

        def position(index):
            _chol.execute_ops(slots, ops[pos:middle])

        def velocity(index):
            _chol.execute_ops(slots, ops[vel:final])

        if position_count:
            nl.fori_loop(0, position_count, position, unroll=False)
        _chol.execute_ops(slots, ops[middle:vel])
        if velocity_count:
            nl.fori_loop(0, velocity_count, velocity, unroll=False)
        result = []
        for index in targets:
            field = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=slots[index])
            result.append(field)
        return tuple(result)

    dtypes = tuple(np.float32 if sizes[name][1] == 'real' else np.int32 for name in inputs)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], dtypes, inputs, outputs)
