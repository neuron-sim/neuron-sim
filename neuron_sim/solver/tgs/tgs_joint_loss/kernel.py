"""Resident TGS dry friction with runtime joint topology and world-frame velocities."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding

BINDING = Binding('tgs_joint_loss',
                  ('xpos', 'xquat', 'linear', 'angular', 'inv_mass', 'inv_inertia', 'body', 'local_axis',
                   'hinge', 'frictionloss', 'valid', 'timestep', 'local_anchor', 'accumulated'),
                  ('xpos', 'xquat', 'linear', 'angular', 'axis', 'response', 'speed', 'delta', 'impulse',
                   'loss', 'budget', 'spent', 'dissipation'))
JointLossTrace = namedtuple('JointLossTrace', BINDING.writes)


def _zeros(cx, rows, width=1):
    result = cx.temp(rows, width)
    cx.issue('fill', result, result, 0.)
    return result


def _put(cx, target, source, mask):
    for col in range(source.shape[1]):
        cx.issue('copy_if', target.cols(col), source.cols(col), mask)


def _gather(cx, field, masks):
    result = _zeros(cx, masks[0].shape[0], field.shape[1])
    for index, mask in enumerate(masks):
        for slot in range(result.shape[0]):
            _put(cx, result.rows(slot, 1), field.rows(index, 1), mask.rows(slot, 1))
    return result


def _geometry(cx, position, quat, ends, unit, anchor, hinge, axis, response):
    rotation = _math.emit_quat_to_mat(cx, quat)
    first, second = ends
    frame = _gather(cx, rotation, first[0])
    world = _math.emit_mat_vec(cx, frame, unit)
    cx.issue('copy', axis, world)
    _math._release(cx, frame, world)
    frame = _gather(cx, rotation, second[0])
    arm = _math.emit_mat_vec(cx, frame, anchor)
    _math._release(cx, frame, rotation)
    origin = _gather(cx, position, first[0])
    lever = _gather(cx, position, second[0])
    cx.issue('sub', lever, lever, origin)
    cx.issue('add', lever, lever, arm)
    cx.release(origin)
    zero = _zeros(cx, axis.shape[0], 3)
    negative = cx.binary('neg', axis)
    cx.issue('fill', response, response, 0.)
    rows = []
    for (_, mass, inertia), offset, direction in zip(ends, (lever, arm), (negative, axis), strict=True):
        translation = cx.binary('copy', direction)
        spin = _math.emit_cross(cx, offset, direction)
        _put(cx, translation, zero, hinge)
        _put(cx, spin, direction, hinge)
        drift = _math._scale(cx, mass, translation)
        turn = _math.emit_mat_vec(cx, inertia, spin)
        jac = _math._join(cx, translation, spin)
        update = _math._join(cx, drift, turn)
        _math._release(cx, translation, spin, drift, turn)
        products = cx.binary('mul', jac, update)
        for col in range(6):
            cx.issue('add', response, response, products.cols(col))
        cx.release(products)
        rows.append((jac, update))
    _math._release(cx, lever, arm, zero, negative)
    zero_scalar = _zeros(cx, response.shape[0])
    positive = cx.binary('greater', response, zero_scalar)
    inverse = emit_recip_or(cx, response, positive, 0.)
    _math._release(cx, positive, zero_scalar)
    return rows, inverse


def _solve(cx, velocity, masks, rows, inverse, bound, weight, total, work, rate, change):
    cx.issue('fill', rate, rate, 0.)
    for side, (jac, _) in zip(masks, rows, strict=True):
        current = _gather(cx, velocity, side)
        cx.issue('mul', current, current, jac)
        for col in range(6):
            cx.issue('add', rate, rate, current.cols(col))
        cx.release(current)
    projected = cx.binary('mul', rate, inverse)
    cx.issue('sub', projected, total, projected)
    lower = cx.binary('neg', bound)
    for left, right, limit in ((projected, bound, bound), (lower, projected, lower)):
        outside = cx.binary('greater', left, right)
        cx.issue('copy_if', projected, limit, outside)
        cx.release(outside)
    cx.issue('sub', change, projected, total)
    cx.issue('copy', total, projected)
    _math._release(cx, projected, lower)
    mean = cx.binary('scale', weight, .5)
    cx.issue('mul', mean, mean, change)
    cx.issue('add', mean, rate, mean)
    cx.issue('mul', mean, change, mean)
    cx.issue('sub', work, work, mean)
    cx.release(mean)
    for side, (_, update) in zip(masks, rows, strict=True):
        increment = _math._scale(cx, change, update)
        for index, mask in enumerate(side):
            target = velocity.rows(index, 1)
            candidate = cx.binary('add', target, increment)
            _put(cx, target, candidate, mask)
            cx.release(candidate)
        cx.release(increment)


def _advance(cx, position, quat, velocity, step, outputs):
    next_pos, next_quat, linear, angular = outputs
    cx.issue('copy', linear, velocity.cols(0, 3))
    cx.issue('copy', angular, velocity.cols(3, 3))
    moved = _math.emit_scale_add(cx, position, step, linear)
    cx.issue('copy', next_pos, moved)
    cx.release(moved)
    direction, speed = emit_normalize3(cx, angular)
    angle = cx.binary('mul', speed, step)
    delta = _math.emit_axis_angle_to_quat(cx, direction, angle)
    rotated = _math.emit_quat_mul(cx, delta, quat)
    normalized = _math._normalize_quat(cx, rotated)
    cx.issue('copy', next_quat, quat)
    _put(cx, next_quat, normalized, speed)
    _math._release(cx, direction, speed, angle, delta, rotated, normalized)


def emit(cx, xpos, xquat, linear, angular, inv_mass, inv_inertia, body, local_axis, hinge, frictionloss,
         valid, timestep, local_anchor, accumulated, *, substeps, iterations):
    """Borrow inputs and return owned traces with time flattened into columns.

    ``accumulated`` (slot, 1) is the impulse of each row in the first substep that the velocities already hold
    (earlier sweeps of the same substep); the first substep's accumulator starts from it on valid slots.
    """
    bodies, slots = xpos.shape[0], valid.shape[0]
    widths = (3, 4, 3, 3, 3, 1, iterations, iterations, 1, 1)
    histories = [cx.temp(bodies if index < 4 else slots, substeps * width) for index, width in enumerate(widths)]
    spent, dissipation = _zeros(cx, slots), _zeros(cx, slots)
    force = cx.select(valid, frictionloss, 0.)
    budget = cx.binary('mul_rows', force, timestep)
    step = cx.binary('scale', timestep, 1. / substeps)
    limit = cx.binary('mul_rows', force, step)
    durations = cx.binary('fill', inv_mass, 1.)
    cx.issue('mul_rows', durations, durations, step)
    _math._release(cx, force, step)
    unit, anchor = _zeros(cx, slots, 3), _zeros(cx, slots, 3)
    _put(cx, unit, local_axis, valid)
    _put(cx, anchor, local_anchor, valid)
    normalized, length = emit_normalize3(cx, unit)
    _put(cx, unit, normalized, valid)
    _math._release(cx, length, normalized)
    zero = _zeros(cx, slots)
    ends = []
    for side in range(2):
        converted = cx.binary('copy', body.cols(side))
        body_id = cx.select(valid, converted, 0.)
        cx.release(converted)
        masks = []
        for index in range(bodies):
            diff = cx.binary('offset', body_id, -float(index))
            mask = cx.binary('fill', zero, 1.)
            cx.issue('copy_if', mask, zero, diff)
            cx.release(diff)
            masks.append(mask)
        cx.release(body_id)
        ends.append((masks, _gather(cx, inv_mass, masks), _gather(cx, inv_inertia, masks)))
    cx.release(zero)
    velocity = _math._join(cx, linear, angular)
    for time in range(substeps):
        trace = [tile.cols(time * width, width) for tile, width in zip(histories, widths, strict=True)]
        axis, response, speed, delta, impulse, loss = trace[4:]
        rows, inverse = _geometry(cx, xpos, xquat, ends, unit, anchor, hinge, axis, response)
        cx.issue('fill', impulse, impulse, 0.)
        if not time:
            cx.issue('copy_if', impulse, accumulated, valid)
        cx.issue('fill', loss, loss, 0.)
        for sweep in range(iterations):
            for slot in range(slots):
                masks = [[mask.rows(slot, 1) for mask in side] for side, _, _ in ends]
                pair = [(jac.rows(slot, 1), update.rows(slot, 1)) for jac, update in rows]
                fields = (inverse, limit, response, impulse, loss, speed.cols(sweep), delta.cols(sweep))
                _solve(cx, velocity, masks, pair, *(tile.rows(slot, 1) for tile in fields))
        for jac, update in rows:
            _math._release(cx, jac, update)
        magnitude = cx.binary('abs', impulse)
        cx.issue('add', spent, spent, magnitude)
        cx.issue('add', dissipation, dissipation, loss)
        _math._release(cx, inverse, magnitude)
        _advance(cx, xpos, xquat, velocity, durations, trace[:4])
        xpos, xquat = trace[:2]
    for masks, mass, inertia in ends:
        _math._release(cx, *masks, mass, inertia)
    _math._release(cx, durations, velocity, limit, unit, anchor)
    return *histories, budget, spent, dissipation


def build(m=None, G=1, *, nbody=2, nslot=1, substeps=1, iterations=1):
    counts = nbody, nslot, substeps, iterations
    if any(type(count) is not int or count < 1 for count in counts):
        raise ValueError('expected positive static dimensions')
    if m is not None:
        return m.cache((__name__, G, *counts), lambda: build(G=G, nbody=nbody, nslot=nslot,
                                                           substeps=substeps, iterations=iterations))
    cx = _conv.Context(G)
    inputs = [cx.temp(nbody, width) for width in (3, 4, 3, 3, 1, 9)]
    inputs.extend((cx.temp(nslot, 2, nl.int32), cx.temp(nslot, 3), cx.temp(nslot, 1, nl.int32),
                   cx.temp(nslot, 1), cx.temp(nslot, 1, nl.int32)))
    inputs.extend((cx.temp(1, 1), cx.temp(nslot, 3), cx.temp(nslot, 1)))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, substeps=substeps, iterations=iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(xpos, xquat, linear, angular, inv_mass, inv_inertia, body, local_axis, hinge, frictionloss,
               valid, timestep, local_anchor, accumulated):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (xpos, xquat, linear, angular, inv_mass, inv_inertia, body, local_axis, hinge, frictionloss,
                   valid, timestep, local_anchor, accumulated)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], tuple(np.int32 if dtype == nl.int32 else np.float32
                                                           for dtype in dtypes[:len(inputs)]))


def tgs_joint_loss(xpos, xquat, linear, angular, inv_mass, inv_inertia, body, local_axis, hinge, frictionloss,
                   valid, timestep, substeps, iterations=1, local_anchor=None, *, accumulated=None, G=1):
    """Simulate float32 batches, restoring logical trace dimensions.

    ``accumulated`` (env, slot), default zero, is the reference's: the first substep's accumulator of each
    valid row starts from it.
    """
    count, bodies = xpos.shape[:2]
    slots = valid.shape[1]
    if not slots:
        body = np.zeros((count, 1, 2), np.int32)
        local_axis = np.zeros((count, 1, 3), np.float32)
        valid = hinge = np.zeros((count, 1), bool)
        frictionloss, local_anchor, accumulated = 0., None, None
    if local_anchor is None:
        local_anchor = np.zeros_like(local_axis)
    accumulated = np.zeros(valid.shape, np.float32) if accumulated is None else np.broadcast_to(accumulated,
                                                                                                 valid.shape)
    fields = (xpos, xquat, linear, angular, inv_mass, inv_inertia, body, local_axis, hinge,
              np.broadcast_to(frictionloss, valid.shape), valid, np.broadcast_to(timestep, (count,)), local_anchor,
              accumulated)
    data = SimpleNamespace(nenv=count, **dict(zip(BINDING.reads, fields, strict=True)))
    kernel = build(G=G, nbody=bodies, nslot=valid.shape[1], substeps=substeps, iterations=iterations)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    tails = ((3,), (4,), (3,), (3,), (3,), (), (iterations,), (iterations,), (), ())
    shapes = [(substeps, *tail) for tail in tails] + [()] * 3
    results = []
    for index, (parts, shape) in enumerate(zip(zip(*batches, strict=True), shapes, strict=True)):
        rows = bodies if index < 4 else slots
        results.append(np.concatenate(parts).reshape(-1, parts[0].shape[2], *shape)[:count, :rows])
    return JointLossTrace(*results)
