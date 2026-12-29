"""Per-view survival counts, trimmed log metering and temporal adaptation."""

from math import ceil, factorial, floor, isfinite, log, prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives import prim_recip
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('auto_exposure', ('linear_rgb', 'valid', 'previous', 'reset', 'dt'),
                  ('histogram', 'target', 'exposure'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


class Spec(NamedTuple):
    cameras: int
    pixels: int
    low: float
    high: float
    lower: float
    upper: float
    bright: float
    dark: float


class AutoExposure(NamedTuple):
    histogram: np.ndarray
    target: np.ndarray
    exposure: np.ndarray


def bind(linear_rgb, valid, previous=None, *, dt, reset=False, low=.02, high=.98,
         min_exposure=1/64, max_exposure=64, tau_bright=.25, tau_dark=1.):
    if valid.ndim < 2 or linear_rgb.shape != (*valid.shape, 3):
        raise ValueError('expected (E,C,...) masks and matching RGB triples')
    if linear_rgb.dtype != np.float32 or valid.dtype != np.bool_:
        raise TypeError('expected float32 RGB and boolean masks')
    shape = valid.shape[:2]
    reset = np.asarray(reset)
    if reset.dtype != np.bool_ or reset.shape not in ((), shape):
        raise ValueError('expected scalar or per-view boolean reset')
    if previous is None:
        previous, reset = np.ones(shape, np.float32), True
    if previous.shape != shape or previous.dtype != np.float32:
        raise ValueError('expected per-view float32 history')
    params = tuple(float(np.float32(value)) for value in (dt, min_exposure, max_exposure, tau_bright, tau_dark))
    elapsed, lower, upper, bright, dark = params
    if not (all(map(isfinite, params)) and elapsed >= 0 and 0 < lower <= upper and min(bright, dark) > 0
            and 0 <= low < high <= 1):
        raise ValueError('invalid metering or adaptation parameters')
    pixels = prod(valid.shape[2:])
    if not pixels:
        valid = np.zeros((*shape, 1), bool)
        linear_rgb = np.zeros((*shape, 1, 3), np.float32)
    spec = Spec(shape[1], max(1, pixels), low, high, lower, upper, bright, dark)
    data = _Data(shape[0], np.float32, linear_rgb, valid, previous, np.broadcast_to(reset, shape),
                 np.full(shape, elapsed, np.float32), np.empty((*shape, 130), np.int64),
                 np.empty(shape, np.float32), np.empty(shape, np.float32))
    return spec, data


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if kind == 'channel':
            nisa.tensor_copy(dst=dst, src=src[:, :, :, right::3], engine=nisa.vector_engine)
        elif kind == 'finite':
            nisa.activation(dst=dst, data=src, op=nl.is_finite)
        elif kind == 'clip':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.maximum, operand0=right[0], op1=nl.minimum,
                               operand1=right[1], engine=nisa.vector_engine)
        elif kind == 'exponent':
            nisa.tensor_copy(dst=dst.view(nl.int32), src=src, engine=nisa.vector_engine)
        elif kind == 'threshold':
            edges = _conv._view(slots, right)
            nisa.tensor_tensor(dst=dst, data1=src.broadcast(2, dst.shape[2]), data2=edges.broadcast(3, dst.shape[3]),
                               op=nl.greater_equal, engine=nisa.vector_engine)
        elif kind == 'sum_edges':
            nisa.tensor_reduce(dst=dst, data=src, op=nl.add, axis=(3,), engine=nisa.vector_engine)
        elif kind in ('equal', 'min', 'max'):
            func = nl.equal if kind == 'equal' else (nl.minimum if kind == 'min' else nl.maximum)
            rhs = _conv._view(slots, right).broadcast(3, src.shape[3])
            nisa.tensor_tensor(dst=dst, data1=src, data2=rhs, op=func, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _issue(cx, kind, dst, src, arg=None):
    cx.ops.append((kind, dst.ref(), src.ref(), arg))
    cx.instructions['Scalar' if kind == 'finite' else 'Vector'] += 1
    return dst


def _exp2(cx, value):
    """Reduce to +/- half a stop; retain expm1 for short adaptation steps."""
    nearest = cx.binary('offset', value, 12582912.)
    cx.issue('offset', nearest, nearest, -12582912.)
    rest = cx.binary('sub', value, nearest)
    cx.issue('scale', rest, rest, log(2))
    series = cx.binary('fill', value, 1 / factorial(8))
    for order in range(7, 0, -1):
        cx.issue('mul', series, series, rest)
        cx.issue('offset', series, series, 1 / factorial(order))
    cx.issue('mul', series, series, rest)
    bits = cx.binary('offset', nearest, 127.)
    cx.issue('scale', bits, bits, 8388608.)
    power = _issue(cx, 'exponent', cx.temp(*value.shape), bits)
    return cx.binary('mul', power, cx.binary('offset', series, 1.)), series


def _survival(cx, model, edges):
    cameras, pixels = model.cameras, model.pixels
    light = cx.temp(cameras, pixels)
    hit = cx.binary('copy', cx.fields['valid'])
    channel = cx.temp(cameras, pixels)
    finite = cx.temp(cameras, pixels)
    for index, weight in enumerate((.2126, .7152, .0722)):
        _issue(cx, 'channel', channel, cx.fields['linear_rgb'], index)
        _issue(cx, 'finite', finite, channel)
        cx.issue('mul', hit, hit, finite)
        _issue(cx, 'clip', channel, channel, (0., float(np.finfo(np.float32).max)))
        cx.issue('scale', channel, channel, weight)
        if index == 0:
            cx.issue('copy', light, channel)
        else:
            cx.issue('add', light, light, channel)
    safe = cx.select(hit, light, -1.)
    for tile in (channel, finite, light):
        cx.release(tile)
    counts = cx.temp(cameras, 131)
    cx.issue('fill', counts, counts, 0.)
    cx.issue('sum_cols', counts.cols(0), hit)
    cx.issue('le', hit, safe, 0.)
    cx.issue('lt', hit, hit, .5)
    cx.issue('sum_cols', counts.cols(1), hit)
    cx.release(hit)
    width = min(128, max(1, 16384 // (cx.G * pixels)))
    for start in range(0, 128, width):
        size = min(width, 128 - start)
        compare = cx.temp(size, pixels)
        for camera in range(cameras):
            _issue(cx, 'threshold', compare, safe.rows(camera, 1), edges.rows(start, size).ref())
            _issue(cx, 'sum_edges', counts.rows(camera, 1).cols(2 + start, size), compare)
        cx.release(compare)
    cx.release(safe)
    return counts


def emit(cx, model, constants):
    edges, indices, starts, stops = constants
    counts = _survival(cx, model, edges)
    fields = cx.fields
    cx.issue('sub', fields['histogram'], counts.cols(0, 130), counts.cols(1, 130))
    count = counts.cols(0)
    match = _issue(cx, 'equal', cx.temp(*indices.shape), indices, count.ref())
    ranks = cx.temp(*indices.shape)

    def cutoff(table):
        cx.issue('mul', ranks, match, table)
        rank = cx.temp(*count.shape)
        cx.issue('sum_cols', rank, ranks)
        return cx.binary('sub', count, rank)

    top, bottom = cutoff(starts), cutoff(stops)
    total = cx.binary('sub', top, bottom)
    tail = counts.cols(1, 129)
    _issue(cx, 'min', tail, tail, top.ref())
    _issue(cx, 'max', tail, tail, bottom.ref())
    positive = cx.binary('greater', tail.cols(0), bottom)
    steps = cx.temp(*count.shape)
    cx.issue('sum_cols', steps, tail.cols(1, 128))
    cx.issue('sub', steps, steps, cx.binary('scale', bottom, 128.))
    weighted = cx.binary('sub', cx.binary('scale', total, 16.), cx.binary('scale', steps, .25))
    empty = cx.binary('lt', total, .5)
    mean = prim_recip.emit_div(cx, weighted, cx.binary('add', total, empty))
    gain, _ = _exp2(cx, mean)
    cx.issue('scale', gain, gain, .18)
    target = fields['target']
    _issue(cx, 'clip', target, cx.select(positive, gain, model.upper), (model.lower, model.upper))
    old = fields['previous']
    retain = _issue(cx, 'finite', cx.temp(*old.shape), old)
    cx.issue('mul', retain, retain, cx.binary('lt', fields['reset'], .5))
    history = cx.select(retain, old, 1.)
    _issue(cx, 'clip', history, history, (model.lower, model.upper))
    cx.issue('copy_if', target, history, empty)
    falling = cx.binary('greater', history, target)
    tau = cx.select(falling, cx.binary('fill', old, model.bright), model.dark)
    rate = prim_recip.emit_div(cx, fields['dt'], tau)
    _issue(cx, 'clip', rate, rate, (0., 87.))
    decay, small = _exp2(cx, cx.binary('scale', rate, -1 / log(2)))
    blend = cx.binary('offset', decay, -1.)
    cx.issue('copy_if', blend, small, cx.binary('lt', rate, .34))
    delta = cx.binary('sub', target, history)
    down = cx.binary('sub', target, cx.binary('mul', delta, decay))
    up = cx.binary('sub', history, cx.binary('mul', delta, blend))
    updated = cx.select(falling, down, up)
    cx.issue('copy_if', updated, history, cx.binary('le', fields['dt'], 0.))
    _issue(cx, 'clip', fields['exposure'], cx.select(retain, updated, target), (model.lower, model.upper))


def build(m: Spec, G=1) -> _conv.Kernel:
    cx = _conv.Context(G)
    cameras, pixels = m.cameras, m.pixels
    widths = (3 * pixels, pixels, 1, 1, 1, 130, 1, 1)
    for name, width in zip(BINDING.reads + BINDING.writes, widths, strict=True):
        dtype = nl.int32 if name in ('valid', 'reset', 'histogram') else nl.float32
        cx.fields[name] = cx.temp(cameras, width, dtype)
    tables = []

    def constant(values, rows, width):
        tile = cx.temp(rows, width)
        array = np.asarray(values, np.float32).reshape(-1, width)
        tables.append((tile.slot, np.broadcast_to(array, cx.shapes[tile.slot]).copy()))
        return tile

    sizes = range(pixels + 1)
    constants = (constant([2 ** (-15.875 + index / 4) for index in range(128)], 128, 1),
                 constant(sizes, cameras, pixels + 1),
                 constant([floor(m.low * size) for size in sizes], cameras, pixels + 1),
                 constant([ceil(m.high * size) for size in sizes], cameras, pixels + 1))
    cx.instructions['DMA'] = len(widths) + len(tables)
    emit(cx, m, constants)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(linear_rgb, valid, previous, reset, dt):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (linear_rgb, valid, previous, reset, dt)
        for index in range(5):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        for slot, values in tables:
            nisa.dma_copy(dst=slots[slot], src=_conv.shared_constant(values))
        _execute(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in range(5, 8)]
        for index in range(3):
            nisa.dma_copy(dst=outputs[index], src=slots[index + 5])
        return outputs[0], outputs[1], outputs[2]

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:5], (np.float32, np.int32, np.float32, np.int32, np.float32))


def adapt(linear_rgb, valid, previous=None, **options):
    spec, data = bind(linear_rgb, valid, previous, **options)
    if data.target.size:
        data = build(spec).simulate(data)
    return AutoExposure(data.histogram, data.target, data.exposure)
