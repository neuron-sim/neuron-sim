"""One resident XPBD base step. Groups share particles, not clocks or bindings."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.pbd.core.pbd_volume.kernel import _geometry
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding(
    'pbd_multirate',
    ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'valid',
     'period', 'phase', 'enabled', 'reset', 'old_tick', 'old_elapsed',
     'rest', 'compliance', 'constraint_id', 'slot_valid', 'old_endpoints', 'old_id',
     'old_rest', 'old_scale', 'old_multiplier'),
    ('predicted_position', 'projected_position', 'recovered_velocity', 'active', 'tick', 'elapsed',
     'endpoints', 'bound_id', 'bound_rest', 'scale', 'multiplier'),
)


def _integer(cx, op, left, right):
    result = cx.temp(*left.shape, nl.int32)
    cx.ops.append((op, result.ref(), left.ref(), right.ref()))
    cx.instructions['GpSimd'] += 1
    return result


def _remainder(slots, refs):
    bits, period, remainder, bit, shifted, prefix, take, amount = [conv._view(slots, ref) for ref in refs]

    def body(index):
        nisa.tensor_scalar(dst=bit, data=bits, op0=nl.right_shift, operand0=30, engine=nisa.vector_engine)
        nisa.tensor_scalar(dst=bits, data=bits, op0=nl.bitwise_and, operand0=0x3fffffff, engine=nisa.vector_engine)
        nisa.tensor_tensor(dst=bits, data1=bits, data2=bits, op=nl.add, engine=nisa.gpsimd_engine)
        nisa.tensor_tensor(dst=shifted, data1=remainder, data2=remainder, op=nl.add, engine=nisa.gpsimd_engine)
        nisa.tensor_tensor(dst=prefix, data1=shifted, data2=bit, op=nl.add, engine=nisa.gpsimd_engine)
        nisa.tensor_tensor(dst=take, data1=prefix, data2=period, op=nl.greater_equal, engine=nisa.gpsimd_engine)
        nisa.tensor_tensor(dst=amount, data1=take, data2=period, op=nl.multiply, engine=nisa.gpsimd_engine)
        nisa.tensor_tensor(dst=remainder, data1=prefix, data2=amount, op=nl.subtract, engine=nisa.gpsimd_engine)

    nl.fori_loop(0, 31, body, unroll=False)


def _execute(slots, ops):
    for op, dst, left, right in ops:
        if op == 'modulo':
            _remainder(slots, dst)
        elif op in ('int_add', 'int_equal'):
            function = nl.add if op == 'int_add' else nl.equal
            nisa.tensor_tensor(dst=conv._view(slots, dst), data1=conv._view(slots, left),
                               data2=conv._view(slots, right), op=function, engine=nisa.gpsimd_engine)
        elif op == 'equal':
            nisa.tensor_tensor(dst=conv._view(slots, dst), data1=conv._view(slots, left),
                               data2=conv._view(slots, right), op=nl.equal, engine=nisa.vector_engine)
        else:
            conv.execute_ops(slots, ((op, dst, left, right),))


def _clock(cx):
    fields = cx.fields
    enabled, tick = fields['enabled'], fields['tick']
    keep = cx.binary('lt', fields['reset'], 1)
    cx.issue('mul', keep, keep, enabled)
    bits = cx.temp(*tick.shape, nl.int32)
    cx.issue('fill', bits, bits, 0)
    cx.issue('copy_if', bits, fields['old_tick'], keep)
    incremented = _integer(cx, 'int_add', bits, enabled)
    cx.issue('or_mask', tick, incremented, 0)
    cx.release(incremented)
    work = [cx.temp(*tick.shape, nl.int32) for _ in range(6)]
    remainder = work[0]
    cx.issue('fill', remainder, remainder, 0)
    cx.ops.append(('modulo', tuple(tile.ref() for tile in (bits, fields['period'], *work)), None, None))
    cx.instructions['Vector'] += 31 * 2
    cx.instructions['GpSimd'] += 31 * 6
    due = _integer(cx, 'int_equal', remainder, fields['phase'])
    for tile in (bits, *work):
        cx.release(tile)
    cx.issue('mul', fields['active'], due, enabled)
    cx.release(due)
    interval = cx.select(keep, fields['old_elapsed'], 0.)
    for index in range(tick.shape[0]):
        row = interval.rows(index, 1)
        cx.issue('add', row, row, fields['timestep'])
    cx.issue('sub', keep, enabled, fields['active'])
    cx.issue('fill', fields['elapsed'], fields['elapsed'], 0.)
    cx.issue('copy_if', fields['elapsed'], interval, keep)
    cx.release(keep)
    return interval


def _inherit(cx, nodes, group, start, old_start, old_count):
    fields = cx.fields
    count = len(nodes)
    live = cx.binary('mul_rows', fields['slot_valid'].rows(start, count), fields['enabled'].rows(group, 1))
    for indices in nodes.T:
        mask = conv.gather_static(cx, fields['valid'], indices)
        cx.issue('mul', live, live, mask)
        cx.release(mask)
    ids = fields['bound_id'].rows(start, count)
    cx.issue('fill', ids, ids, -1)
    cx.issue('copy_if', ids, fields['constraint_id'].rows(start, count), live)
    retain = cx.binary('lt', fields['reset'].rows(group, 1), 1)
    zero = cx.binary('fill', retain, 0.)
    for slot, endpoints in enumerate(nodes):
        index = start + slot
        current = fields['endpoints'].rows(index, 1)
        for axis in range(4):
            node = int(endpoints[axis]) if axis < len(endpoints) else -1
            cx.issue('fill', current.cols(axis), current.cols(axis), node)
        eligible = cx.binary('mul', retain, live.rows(slot, 1))
        soft = cx.binary('greater', fields['compliance'].rows(index, 1), zero)
        for old in range(old_start, old_start + old_count):
            same_id = _integer(cx, 'int_equal', ids.rows(slot, 1), fields['old_id'].rows(old, 1))
            match = cx.binary('mul', eligible, same_id)
            cx.release(same_id)
            same_nodes = _integer(cx, 'int_equal', current, fields['old_endpoints'].rows(old, 1))
            all_equal = cx.temp(1, 1)
            cx.issue('min_cols', all_equal, same_nodes)
            cx.release(same_nodes)
            cx.issue('mul', match, match, all_equal)
            old_soft = cx.binary('greater', fields['old_scale'].rows(old, 1), zero)
            for left, right in ((soft, old_soft), (fields['rest'].rows(index, 1), fields['old_rest'].rows(old, 1))):
                cx.ops.append(('equal', all_equal.ref(), left.ref(), right.ref()))
                cx.instructions['Vector'] += 1
                cx.issue('mul', match, match, all_equal)
            cx.release(old_soft)
            cx.release(all_equal)
            for name in ('scale', 'multiplier'):
                cx.issue('copy_if', fields[name].rows(index, 1), fields['old_' + name].rows(old, 1), match)
            cx.release(match)
        cx.release(soft)
        cx.release(eligible)
    cx.release(zero)
    cx.release(retain)
    cx.issue('mul_rows', live, live, fields['active'].rows(group, 1))
    return live


def _rescale(cx, event, interval, compliance, scale, multiplier):
    square = cx.binary('mul', interval, interval)
    ones = cx.binary('fill', scale, 1.)
    divisor = cx.binary('mul_rows', ones, square)
    cx.release(square)
    cx.issue('neg', ones, ones)
    zero = cx.binary('fill', scale, 0.)
    positive = cx.binary('greater', compliance, zero)
    cx.release(zero)
    numerator = cx.select(positive, compliance, ones)
    cx.release(ones)
    updated = emit_div(cx, numerator, divisor)
    cx.release(numerator)
    cx.release(divisor)
    alpha = cx.select(positive, updated, 0.)
    cx.release(positive)
    safe = cx.select(event, updated, 1.)
    ratio = emit_div(cx, scale, safe)
    cx.release(safe)
    cx.issue('mul', ratio, ratio, multiplier)
    cx.issue('copy_if', multiplier, ratio, event)
    cx.issue('copy_if', scale, updated, event)
    cx.release(ratio)
    cx.release(updated)
    return alpha


def _project(cx, nodes, event, rest, alpha, multiplier):
    position = cx.fields['projected_position']
    if nodes.shape[1] == 2:
        origin, edge = [conv.gather_static(cx, position, indices) for indices in nodes.T]
        cx.issue('sub', edge, edge, origin)
        cx.release(origin)
        value = _normalize(cx, edge)
        gradients = (cx.binary('neg', edge), edge)
    else:
        value = cx.temp(len(nodes), 1)
        original = cx.fields
        cx.fields = {'xpos': position, 'volume': value}
        gradients = _geometry(cx, nodes)
        cx.fields = original
    weights = [conv.gather_static(cx, cx.fields['inv_mass'], indices) for indices in nodes.T]
    denominator = cx.binary('fill', rest, 0.)
    for weight, gradient in zip(weights, gradients, strict=True):
        term = emit_dot3(cx, gradient, gradient)
        cx.issue('mul', term, term, weight)
        cx.issue('add', denominator, denominator, term)
        cx.release(term)
    zero = cx.binary('fill', rest, 0.)
    solve = cx.binary('greater', denominator, zero)
    cx.release(zero)
    cx.issue('mul', solve, solve, event)
    cx.issue('add', denominator, denominator, alpha)
    safe = cx.select(solve, denominator, 1.)
    cx.release(denominator)
    cx.issue('sub', value, rest, value)
    penalty = cx.binary('mul', alpha, multiplier)
    cx.issue('sub', value, value, penalty)
    cx.release(penalty)
    change = emit_div(cx, value, safe)
    cx.release(value)
    cx.release(safe)
    # A row's change is scaled by the reciprocal of the largest solved-row count among its nodes, for the multiplier
    # and the motion alike.
    count = cx.binary('fill', cx.fields['inv_mass'], 0.)
    emit_count(cx, count, solve, nodes)
    scale = emit_row_scale(cx, count, nodes)
    cx.release(count)
    cx.issue('mul', change, change, scale)
    cx.release(scale)
    updated = cx.binary('add', multiplier, change)
    cx.issue('copy_if', multiplier, updated, solve)
    cx.release(updated)
    total = cx.binary('fill', position, 0.)
    for weight, gradient in zip(weights, gradients, strict=True):
        cx.issue('mul', weight, weight, change)
        for axis in range(3):
            component = gradient.cols(axis)
            term = cx.binary('mul', component, weight)
            cx.issue('fill', component, component, 0.)
            cx.issue('copy_if', component, term, solve)
            cx.release(term)
        cx.release(weight)
    for slot, endpoints in enumerate(nodes):
        for node, gradient in zip(endpoints, gradients, strict=True):
            target = total.rows(int(node), 1)
            cx.issue('add', target, target, gradient.rows(slot, 1))
    cx.issue('add', position, position, total)
    for tile in (*gradients, change, solve, total):
        cx.release(tile)


def _advance_groups(cx, groups, iterations, old_counts):
    fields = cx.fields
    interval = _clock(cx)
    if 'rest' not in fields:
        cx.release(interval)
        return
    cx.issue('copy', fields['bound_rest'], fields['rest'])
    for name in ('scale', 'multiplier'):
        cx.issue('fill', fields[name], fields[name], 0.)
    start = old_start = 0
    for group, (nodes, old_count) in enumerate(zip(groups, old_counts, strict=True)):
        count = len(nodes)
        if count:
            event = _inherit(cx, nodes, group, start, old_start, old_count)
            rest, compliance, scale, multiplier = [fields[name].rows(start, count)
                                                   for name in ('rest', 'compliance', 'scale', 'multiplier')]
            alpha = _rescale(cx, event, interval.rows(group, 1), compliance, scale, multiplier)
            for _ in range(iterations):
                _project(cx, nodes, event, rest, alpha, multiplier)
            cx.release(alpha)
            cx.release(event)
        start += count
        old_start += old_count
    cx.release(interval)


def emit(cx, model, constants):
    groups, iterations, old_counts = model
    fields = cx.fields
    dt, position = fields['timestep'], fields['position']
    prediction, projected = fields['predicted_position'], fields['projected_position']
    zero = cx.binary('fill', fields['inv_mass'], 0.)
    dynamic = cx.binary('greater', fields['inv_mass'], zero)
    cx.issue('mul', dynamic, dynamic, fields['valid'])
    cx.release(zero)
    cx.issue('fill', prediction, prediction, 0.)
    for axis in range(3):
        speed = cx.binary('mul_rows', fields['acceleration'].cols(axis), dt)
        cx.issue('add', speed, speed, fields['velocity'].cols(axis))
        cx.issue('mul_rows', speed, speed, dt)
        cx.issue('add', speed, speed, position.cols(axis))
        cx.issue('copy_if', prediction.cols(axis), position.cols(axis), fields['valid'])
        cx.issue('copy_if', prediction.cols(axis), speed, dynamic)
        cx.release(speed)
    cx.issue('copy', projected, prediction)
    if groups:
        _advance_groups(cx, groups, iterations, old_counts)
    delta = cx.binary('sub', projected, position)
    duration = cx.binary('fill', delta, 1.)
    for axis in range(3):
        cx.issue('mul_rows', duration.cols(axis), duration.cols(axis), dt)
    speed = emit_div(cx, delta, duration)
    recovered = fields['recovered_velocity']
    cx.issue('fill', recovered, recovered, 0.)
    for axis in range(3):
        cx.issue('copy_if', recovered.cols(axis), speed.cols(axis), dynamic)
    for tile in (delta, duration, speed, dynamic):
        cx.release(tile)


def _launch(inputs, shapes, dtypes, ops, outputs):
    slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
    for index, field in enumerate(inputs):
        nisa.dma_copy(dst=slots[index], src=field)
    _execute(slots, ops)
    result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
    for index, slot in enumerate(outputs):
        nisa.dma_copy(dst=result[index], src=slots[slot])
    return result


def build(endpoints, nparticle, iterations=1, G=1, *, old_counts=None):
    """Bind ordered topology only. Previous endpoints are padded to four columns with -1."""
    groups = tuple(np.asarray(nodes) for nodes in endpoints)
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    for nodes in groups:
        if (nodes.ndim != 2 or nodes.shape[1] not in (2, 4) or nodes.dtype.kind not in 'iu'
                or any(min(row) < 0 or max(row) >= nparticle or len(set(row)) != len(row) for row in nodes)):
            raise ValueError('expected distinct in-range pairs or tetrahedra')
    count = sum(map(len, groups))
    old_counts = tuple(map(len, groups)) if old_counts is None else tuple(old_counts)
    if len(old_counts) != len(groups) or any(size < 0 for size in old_counts):
        raise ValueError('expected a nonnegative history size per group')
    reads, writes = BINDING.reads, BINDING.writes
    if not count:
        reads, writes = (reads[:12], writes[:6]) if groups else (reads[:6], writes[:3])
    cx = conv.Context(G)
    integers = ('valid', 'period', 'phase', 'enabled', 'reset', 'old_tick', 'constraint_id', 'slot_valid',
                'old_endpoints', 'old_id', 'active', 'tick', 'endpoints', 'bound_id')
    vectors = ('position', 'velocity', 'acceleration', *BINDING.writes[:3])
    for name in (*reads, *writes):
        if name == 'timestep':
            rows = 1
        elif name in (*vectors, 'inv_mass', 'valid'):
            rows = nparticle
        elif name in (*BINDING.reads[6:12], 'active', 'tick', 'elapsed'):
            rows = len(groups)
        else:
            rows = max(1, sum(old_counts)) if name.startswith('old_') else count
        width = 3 if name in vectors else 4 if name.endswith('endpoints') else 1
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in integers else nl.float32)
    emit(cx, (groups, iterations, old_counts), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += len(reads) + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError('multirate slot allocation exceeds SBUF')

    @nki.jit
    def free_step(timestep, position, velocity, acceleration, inv_mass, valid):
        inputs = (timestep, position, velocity, acceleration, inv_mass, valid)
        result = _launch(inputs, shapes, dtypes, ops, outputs)
        return result[0], result[1], result[2]

    @nki.jit
    def clock_step(timestep, position, velocity, acceleration, inv_mass, valid, period, phase, enabled, reset,
                   old_tick, old_elapsed):
        inputs = (timestep, position, velocity, acceleration, inv_mass, valid, period, phase, enabled, reset,
                  old_tick, old_elapsed)
        result = _launch(inputs, shapes, dtypes, ops, outputs)
        return result[0], result[1], result[2], result[3], result[4], result[5]

    @nki.jit
    def step(timestep, position, velocity, acceleration, inv_mass, valid, period, phase, enabled, reset,
             old_tick, old_elapsed, rest, compliance, constraint_id, slot_valid, old_endpoints, old_id,
             old_rest, old_scale, old_multiplier):
        inputs = (timestep, position, velocity, acceleration, inv_mass, valid, period, phase, enabled, reset,
                  old_tick, old_elapsed, rest, compliance, constraint_id, slot_valid, old_endpoints, old_id,
                  old_rest, old_scale, old_multiplier)
        result = _launch(inputs, shapes, dtypes, ops, outputs)
        return (result[0], result[1], result[2], result[3], result[4], result[5], result[6], result[7],
                result[8], result[9], result[10])

    inputs = tuple(np.int32 if name in integers else np.float32 for name in reads)
    function = step if count else clock_step if groups else free_step
    return conv.Kernel(BINDING.segment, reads, writes, G, cx.instructions, cx.slot_bytes,
                       function, shapes[:len(inputs)], inputs)
