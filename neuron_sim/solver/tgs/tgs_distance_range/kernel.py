"""Fixed-budget distance limits for independent rigid pairs."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('tgs_distance_range',
                  ('xpos', 'xquat', 'linear', 'angular', 'inv_mass', 'inv_inertia', 'local_anchor',
                   'lower', 'upper', 'valid', 'beta', 'max_impulse', 'accumulated'),
                  ('anchor', 'distance', 'axis', 'side', 'active', 'bias', 'response', 'impulse',
                   'linear', 'angular', 'xpos', 'xquat', 'total_impulse'))
_INPUTS = ((2, 3), (2, 4), (2, 3), (2, 3), (2,), (2, 3, 3), (2, 3), (), (), (), (), (), ())
_HISTORY = ((2, 3), (), (3,), (), (), (), (), (), (2, 3), (2, 3), (2, 3), (2, 4))
DistanceRangeTrace = namedtuple('DistanceRangeTrace', BINDING.writes)


def _pair(cx, scalar):
    result = cx.temp(2, 1)
    for body in range(2):
        cx.issue('copy', result.rows(body, 1), scalar)
    return result


def _project(cx, translation, rotation, linear, angular):
    terms = cx.binary('mul', translation, linear)
    torque = cx.binary('mul', rotation, angular)
    cx.issue('add', terms, terms, torque)
    result = cx.binary('add', terms.rows(0, 1).cols(0), terms.rows(0, 1).cols(1))
    for body, col in ((0, 2), (1, 0), (1, 1), (1, 2)):
        cx.issue('add', result, result, terms.rows(body, 1).cols(col))
    _math._release(cx, terms, torque)
    return result


def _geometry(cx, anchor, lower, upper, beta, duration, cap, zero):
    offset = cx.binary('sub', anchor.rows(1, 1), anchor.rows(0, 1))
    squared = _math.emit_dot3(cx, offset, offset)
    distinct = cx.binary('greater', squared, zero)
    safe = cx.select(distinct, squared, 1.)
    inverse = emit_rsqrt(cx, safe)
    distance = cx.binary('mul', squared, inverse)
    axis = _math._scale(cx, inverse, offset)
    _math._release(cx, offset, squared, safe, inverse)

    above = cx.binary('greater', distance, lower)
    below = cx.binary('greater', upper, distance)
    inside = cx.binary('mul', above, below)
    active = cx.select(inside, zero, distinct)
    interval = cx.binary('greater', upper, lower)
    unilateral = cx.binary('mul', active, interval)
    pull = cx.binary('mul', unilateral, above)
    push = cx.select(above, zero, unilateral)
    side = cx.binary('sub', push, pull)
    target = cx.select(pull, upper, lower)
    cx.issue('sub', target, target, distance)
    cx.issue('mul', target, target, beta)
    cx.issue('scale', target, target, 1. / duration)
    bias = cx.select(active, target, 0.)
    negative = cx.binary('neg', cap)
    minimum = cx.select(push, zero, negative)
    maximum = cx.select(pull, zero, cap)
    _math._release(cx, distinct, above, below, inside, interval, unilateral, pull, push, target, negative)
    return distance, axis, side, active, bias, minimum, maximum


def _solve(cx, arm, axis, active, bias, minimum, maximum, mass, inertia, linear, angular, iterations, zero, valid,
           start):
    translation = cx.temp(2, 3)
    cx.issue('neg', translation.rows(0, 1), axis)
    cx.issue('copy', translation.rows(1, 1), axis)
    rotation = _math.emit_cross(cx, arm, translation)
    push = _math._scale(cx, mass, translation)
    spin = _math.emit_mat_vec(cx, inertia, rotation)
    raw = _project(cx, translation, rotation, push, spin)
    response = cx.select(valid, raw, 0.)
    cx.release(raw)
    solve = cx.binary('greater', response, zero)
    cx.issue('mul', solve, solve, active)
    inverse = emit_recip_or(cx, response, solve, 0.)
    solving = _pair(cx, solve)
    impulse = cx.binary('fill', zero, 0.) if start is None else cx.select(valid, start, 0.)
    for _ in range(iterations):
        trial = _project(cx, translation, rotation, linear, angular)
        cx.issue('sub', trial, bias, trial)
        cx.issue('mul', trial, trial, inverse)
        cx.issue('add', trial, impulse, trial)
        low = cx.binary('greater', minimum, trial)
        high = cx.binary('greater', trial, maximum)
        cx.issue('copy_if', trial, minimum, low)
        cx.issue('copy_if', trial, maximum, high)
        updated = cx.select(solve, trial, 0.)
        delta = cx.binary('sub', updated, impulse)
        pair_delta = _pair(cx, delta)
        for state, direction in ((linear, push), (angular, spin)):
            candidate = _math.emit_scale_add(cx, state, pair_delta, direction)
            for col in range(3):
                cx.issue('copy_if', state.cols(col), candidate.cols(col), solving)
            cx.release(candidate)
        _math._release(cx, trial, low, high, impulse, delta, pair_delta)
        impulse = updated
    _math._release(cx, translation, rotation, push, spin, solve, solving, inverse)
    return response, impulse


def _advance(cx, xpos, xquat, linear, angular, enabled, duration):
    position = cx.binary('scale', linear, duration)
    cx.issue('add', position, xpos, position)
    for col in range(3):
        cx.issue('copy_if', xpos.cols(col), position.cols(col), enabled)
    cx.release(position)
    direction, speed = emit_normalize3(cx, angular)
    angle = cx.binary('scale', speed, duration)
    turn = _math.emit_axis_angle_to_quat(cx, direction, angle)
    rotated = _math.emit_quat_mul(cx, turn, xquat)
    unit = _math._normalize_quat(cx, rotated)
    moving = cx.select(enabled, speed, 0.)
    for col in range(4):
        cx.issue('copy_if', xquat.cols(col), unit.cols(col), moving)
    _math._release(cx, direction, speed, angle, turn, rotated, unit, moving)


def emit(cx, xpos, xquat, linear, angular, mass, inertia, local, lower, upper, valid, beta, cap, accumulated,
         *, duration, substeps, iterations):
    """Borrow inputs and advance the four state tiles in place, returning owned histories.

    ``accumulated`` is the pair's impulse in the first substep that the velocities already hold (earlier sweeps
    of the same substep); the first substep's accumulator of a valid pair starts from it.
    """
    history = [cx.temp(substeps * (tail[0] if len(tail) == 2 else 1), tail[-1] if tail else 1,
                       nl.int32 if name in ('side', 'active') else nl.float32)
               for name, tail in zip(BINDING.writes[:-1], _HISTORY, strict=True)]
    zero = cx.binary('fill', lower, 0.)
    one = cx.binary('fill', lower, 1.)
    mask = cx.select(valid, one, 0.)
    enabled = _pair(cx, mask)
    total = cx.binary('fill', lower, 0.)
    for step in range(substeps):
        arm = _math.emit_rotate(cx, local, xquat)
        world = cx.binary('add', xpos, arm)
        anchor = cx.binary('fill', world, 0.)
        for col in range(3):
            cx.issue('copy_if', anchor.cols(col), world.cols(col), enabled)
        cx.release(world)
        distance, axis, side, active, bias, minimum, maximum = _geometry(
            cx, anchor, lower, upper, beta, duration, cap, zero)
        response, impulse = _solve(cx, arm, axis, active, bias, minimum, maximum, mass, inertia,
                                   linear, angular, iterations, zero, valid,
                                   None if step else accumulated)
        cx.issue('add', total, total, impulse)
        _advance(cx, xpos, xquat, linear, angular, enabled, duration)
        diagnostics = anchor, distance, axis, side, active, bias, response, impulse
        for output, field in zip(history, (*diagnostics, linear, angular, xpos, xquat), strict=True):
            rows = field.shape[0]
            cx.issue('copy', output.rows(step * rows, rows), field)
        _math._release(cx, arm, minimum, maximum, *diagnostics)
    _math._release(cx, zero, one, mask, enabled)
    return *history, total


def build(timestep, substeps, iterations, G=1):
    """Specialize time and loop budgets, never pair geometry or bounds."""
    for count in (substeps, iterations):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count <= 0:
            raise ValueError('expected positive integer counts')
    duration = float(np.float32(timestep) / np.float32(substeps))
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError('expected finite positive timestep')
    cx = _conv.Context(G)
    inputs = [cx.temp(rows, width, nl.int32 if name == 'valid' else nl.float32)
              for name, rows, width in zip(BINDING.reads, (2,) * 7 + (1,) * 6,
                                           (3, 4, 3, 3, 1, 9, 3, 1, 1, 1, 1, 1, 1), strict=True)]
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, duration=duration, substeps=int(substeps),
                                               iterations=int(iterations)))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, linear, angular, inv_mass, inv_inertia, local_anchor,
               lower, upper, valid, beta, max_impulse, accumulated):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        fields = (xpos, xquat, linear, angular, inv_mass, inv_inertia, local_anchor,
                  lower, upper, valid, beta, max_impulse, accumulated)
        for index, field in enumerate(fields):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        result = []
        for port in outputs:
            output = nl.ndarray(shapes[port], dtypes[port], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[port])
            result.append(output)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], tuple(np.int32 if key == 'valid' else np.float32
                                                           for key in BINDING.reads))


def tgs_distance_range(xpos, xquat, linear, angular, inv_mass, inv_inertia, local_anchor,
                       lower, upper, valid, timestep, substeps, iterations, beta=1, max_impulse=np.inf, *,
                       accumulated=None, G=1):
    """Simulate float32 pairs, inserting the history axis after the batch axes.

    ``accumulated`` (batch), default zero, is the reference's: the first substep's accumulator of each valid
    pair starts from it.
    """
    if xpos.dtype != np.float32 or xpos.shape[-2:] != (2, 3) or np.asarray(valid).dtype != np.bool_:
        raise TypeError('expected float32 positions and boolean valid')
    batch = xpos.shape[:-2]
    fields = (xpos, xquat, linear, angular, inv_mass, inv_inertia, local_anchor, lower, upper, valid, beta, max_impulse,
              np.zeros((), np.float32) if accumulated is None else accumulated)
    data = SimpleNamespace(nenv=xpos.size // 6)
    for name, value, tail in zip(BINDING.reads, fields, _INPUTS, strict=True):
        setattr(data, name, np.broadcast_to(value, batch + tail).reshape(-1, *tail))
    for enabled, low, high, cap in zip(data.valid, data.lower, data.upper, data.max_impulse, strict=True):
        if enabled and not (0 <= low <= high and cap >= 0):
            raise ValueError('expected ordered nonnegative distances and nonnegative cap')
    kernel = build(timestep, substeps, iterations, G)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    result = {}
    for index, name in enumerate(BINDING.writes):
        tail = (substeps, *_HISTORY[index]) if index < len(_HISTORY) else ()
        dtype = {'side': np.int8, 'active': np.bool_}.get(name, np.float32)
        values = np.concatenate([part[index] for part in batches]) if batches else np.empty(0, dtype)
        result[name] = values.reshape(-1, *tail)[:data.nenv].reshape(batch + tail).astype(dtype, copy=False)
    return DistanceRangeTrace(**result)
