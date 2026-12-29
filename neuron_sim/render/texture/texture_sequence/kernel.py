"""Runtime frame selection and joint filtering of seven texture channels."""

from dataclasses import dataclass
from math import prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip
from neuron_sim.render.texture.texture_sample import kernel as texture_sample
from neuron_sim.types import Binding, make_data_class


class SequenceSample(NamedTuple):
    rgb: np.ndarray
    alpha: np.ndarray
    normal_rgb: np.ndarray
    frames: np.ndarray
    weight: np.ndarray
    valid: np.ndarray


BINDING = Binding('texture_sequence', ('times', 'pixels', 'layers', 'clock', 'loop', 'uv', 'mask'),
                  SequenceSample._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class TextureSpec:
    frames: int
    height: int
    width: int
    samples: int
    byte: tuple[bool, ...]


def bind(frame_time, rgb, alpha, normal_rgb, layer_valid, display_time, uv, valid, *, period,
         rate=1, offset=0, loop=False):
    shape = valid.shape
    if not shape or uv.shape != (*shape, 2) or display_time.shape != shape[:1]:
        raise ValueError('expected matching display times, UV and pixel mask')
    if any(value.dtype != np.float32 for value in (frame_time, display_time, uv)):
        raise TypeError('kernel times and UV must be float32')
    rate, offset, loop = np.asarray(rate, np.float32), np.asarray(offset, np.float32), np.asarray(loop)
    if any(value.shape not in ((), shape[:1]) for value in (rate, offset, loop)):
        raise ValueError('expected scalar or per-environment settings')
    if any(value.dtype != np.bool_ for value in (valid, layer_valid, loop)):
        raise TypeError('expected boolean masks and loop')
    period = np.asarray(period, np.float32)
    if (frame_time.ndim != 1 or not frame_time.size or frame_time[0] != 0 or not np.isfinite(frame_time).all()
            or not (frame_time[1:] > frame_time[:-1]).all() or period.ndim or not np.isfinite(period)
            or period <= frame_time[-1]):
        raise ValueError('expected increasing times from zero and a finite longer period')
    if (layer_valid.shape != frame_time.shape or alpha.ndim != 3 or alpha.shape[:1] != frame_time.shape
            or not alpha.size or rgb.shape != (*alpha.shape, 3) or normal_rgb.shape != rgb.shape):
        raise ValueError('expected matching nonempty layers')
    images = (rgb, alpha[..., None], normal_rgb)
    if any(image.dtype not in (np.float32, np.uint8) for image in images):
        raise TypeError('expected float32 or uint8 textures')
    spec = TextureSpec(*alpha.shape, prod(shape[1:]), tuple(image.dtype == np.uint8 for image in images))
    pixels = np.concatenate(images, axis=-1, dtype=np.float32).reshape(-1)
    clock = np.stack((display_time, np.broadcast_to(rate, shape[:1]), np.broadcast_to(offset, shape[:1])), axis=-1)

    def shared(array):
        return np.broadcast_to(array, (shape[0], array.size))

    return spec, _Data(shape[0], np.float32, shared(np.concatenate((frame_time, period.reshape(1)))), shared(pixels),
                       shared(layer_valid), clock, np.broadcast_to(loop, shape[:1]), uv, valid,
                       np.empty((*shape, 3), np.float32), np.empty(shape, np.float32),
                       np.empty((*shape, 3), np.float32), np.empty((*shape, 2), np.int64),
                       np.empty(shape, np.float32), np.empty(shape, bool))


def _reduce_period(slots, body):
    def iteration(index):
        _conv.execute_ops(slots, body)
    nl.fori_loop(0, 8, iteration, unroll=False)


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'reduce_period':
            _reduce_period(slots, right)
        elif kind == 'weight':
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right).broadcast(3, 7), op=nl.multiply,
                               engine=nisa.vector_engine)
        else:
            texture_sample._execute(slots, (instruction,))


def _issue(cx, kind, dst, src, arg=None):
    cx.ops.append((kind, dst.ref(), src.ref(), arg.ref() if isinstance(arg, _conv.Tile) else arg))
    engine = {'finite': 'Scalar', 'lookup': 'GpSimd'}.get(kind, 'Vector')
    cx.instructions[engine] += cx.G if kind == 'lookup' else 1


def _modulus(cx, phase, period):
    """Binary long division in three 96-bit bands, from largest divisor down."""
    middle = cx.binary('scale', period, 2.**96)
    high = cx.binary('scale', middle, 2.**96)
    for base in (high, middle, period):
        factor = cx.binary('fill', period, 2.**84)
        begin = len(cx.ops)
        block = cx.binary('mul', base, factor)
        for power in reversed(range(12)):
            step = cx.binary('scale', block, 2.**power)
            difference = cx.binary('sub', phase, step)
            take = cx.binary('ge', difference, 0.)
            cx.issue('copy_if', phase, difference, take)
            for tile in (step, difference, take):
                cx.release(tile)
        cx.issue('scale', factor, factor, 2.**-12)
        body = tuple(cx.ops[begin:])
        cx.ops[begin:] = [('reduce_period', phase.ref(), base.ref(), body)]
        cx.release(block)
        cx.release(factor)
    cx.release(high)
    cx.release(middle)


def _seek(cx, count):
    fields = cx.fields
    times, layers, clock = fields['times'], fields['layers'], fields['clock']
    period = times.cols(count)
    local = cx.binary('mul', clock.cols(0), clock.cols(1))
    cx.issue('add', local, local, clock.cols(2))
    finite = cx.temp(1, 1)
    _issue(cx, 'finite', finite, local)
    safe = cx.select(finite, local, 0.)
    cx.release(local)
    phase = cx.binary('abs', safe)
    _modulus(cx, phase, period)
    negative = cx.binary('lt', safe, 0.)
    reverse = cx.binary('sub', period, phase)
    cx.issue('copy_if', phase, reverse, negative)
    wrapped = cx.binary('greater', period, phase)
    cx.issue('mul', phase, phase, wrapped)
    last = times.cols(count - 1)
    past = cx.binary('greater', safe, last)
    cx.issue('copy_if', safe, last, past)
    cx.issue('copy_if', safe, times.cols(0), negative)
    cx.issue('copy_if', safe, phase, fields['loop'])
    for tile in (negative, reverse, wrapped, phase, past):
        cx.release(tile)

    start, end = cx.binary('copy', last), cx.binary('copy', period)
    first, second = cx.binary('fill', last, float(count - 1)), cx.binary('fill', last, 0.)
    left, right = cx.temp(1, 1, nl.int32), cx.temp(1, 1, nl.int32)
    cx.issue('copy', left, layers.cols(count - 1))
    cx.issue('copy', right, layers.cols(0))
    for index in reversed(range(count - 1)):
        before = cx.binary('greater', times.cols(index + 1), safe)
        number = cx.binary('fill', last, float(index))
        cx.issue('copy_if', first, number, before)
        cx.issue('offset', number, number, 1.)
        cx.issue('copy_if', second, number, before)
        for dst, src in ((start, times.cols(index)), (end, times.cols(index + 1)),
                         (left, layers.cols(index)), (right, layers.cols(index + 1))):
            cx.issue('copy_if', dst, src, before)
        cx.release(number)
        cx.release(before)
    cx.issue('sub', safe, safe, start)
    cx.issue('sub', end, end, start)
    weight = prim_recip.emit_div(cx, safe, end)
    if count == 1:
        cx.issue('fill', weight, weight, 0.)
    else:
        remaining = cx.binary('sub', end, safe)
        rounded_end = cx.binary('le', remaining, 0.)
        cx.issue('copy_if', first, second, rounded_end)
        cx.issue('copy_if', left, right, rounded_end)
        cx.issue('copy_if', weight, times.cols(0), rounded_end)
        cx.release(remaining)
        cx.release(rounded_end)
    at_key = cx.binary('le', weight, 0.)
    cx.issue('copy_if', second, first, at_key)
    cx.issue('copy_if', right, left, at_key)
    cx.issue('mul', finite, finite, left)
    cx.issue('mul', finite, finite, right)
    for tile in (safe, start, end, left, right, at_key):
        cx.release(tile)
    return first, second, weight, finite


def emit(cx, model, lut):
    fields = cx.fields
    count = model.samples
    first, second, weight, available = _seek(cx, model.frames)
    finite = cx.temp(count, 2)
    _issue(cx, 'finite', finite, fields['uv'])
    ok = fields['valid']
    cx.issue('min_cols', ok, finite)
    cx.issue('mul', ok, ok, fields['mask'])
    cx.issue('mul_rows', ok, ok, available)
    coords = cx.select(finite, fields['uv'], 0.)
    _issue(cx, 'clamp', coords, coords, 1.)
    cx.release(finite)
    cx.release(available)
    ones = cx.binary('fill', ok, 1.)
    sources = []
    for index, number in enumerate((first, second)):
        expanded = cx.binary('mul_rows', ones, number)
        output = fields['frames'].cols(index)
        committed = cx.select(ok, expanded, -1.)
        cx.issue('copy', output, committed)
        cx.release(committed)
        cx.issue('scale', expanded, expanded, float(model.height * model.width))
        sources.append(expanded)
        cx.release(number)
    time = cx.binary('mul_rows', ones, weight)
    cx.issue('mul', fields['weight'], time, ok)
    cx.release(ones)
    cx.release(weight)

    def axis(coord, size):
        position = cx.binary('scale', coord, float(size))
        cx.issue('offset', position, position, -.5)
        _issue(cx, 'clamp', position, position, float(size - 1))
        rounded = cx.temp(count, 1, nl.int32)
        cx.issue('copy', rounded, position)
        lower = cx.binary('greater', rounded, position)
        cx.issue('sub', lower, rounded, lower)
        cx.release(rounded)
        cx.issue('sub', position, position, lower)
        upper = cx.binary('offset', lower, 1.)
        _issue(cx, 'clamp', upper, upper, float(size - 1))
        return lower, upper, position

    def gather(base, offset):
        address = cx.binary('add', base, offset)
        cx.issue('scale', address, address, 7.)
        indices = cx.temp(count, 7, nl.uint32)
        for channel in range(7):
            cx.issue('offset', indices.cols(channel), address, float(channel))
        values = cx.temp(count, 7)
        _issue(cx, 'lookup', values, fields['pixels'], indices)
        for byte, start, width in zip(model.byte, (0, 3, 4), (3, 1, 3), strict=True):
            if byte:
                codes = cx.temp(count, width, nl.uint32)
                part = values.cols(start, width)
                cx.issue('copy', codes, part)
                _issue(cx, 'lookup', part, lut, codes)
                cx.release(codes)
        cx.release(indices)
        cx.release(address)
        return values

    def blend(left, right, fraction):
        other = cx.binary('scale', fraction, -1.)
        cx.issue('offset', other, other, 1.)
        _issue(cx, 'weight', left, left, other)
        _issue(cx, 'weight', right, right, fraction)
        cx.issue('add', left, left, right)
        cx.release(other)
        cx.release(right)
        return left

    left, right, horizontal = axis(coords.cols(0), model.width)
    top, bottom, vertical = axis(coords.cols(1), model.height)
    cx.release(coords)
    rows = []
    for row in (top, bottom):
        cx.issue('scale', row, row, float(model.width))
        pair = []
        for column in (left, right):
            offset = cx.binary('add', row, column)
            pair.append(blend(gather(sources[0], offset), gather(sources[1], offset), time))
            cx.release(offset)
        rows.append(blend(*pair, horizontal))
    result = blend(*rows, vertical)
    for name, start in (('rgb', 0), ('alpha', 3), ('normal_rgb', 4)):
        output = fields[name]
        cx.issue('fill', output, output, 0.)
        for channel in range(output.shape[1]):
            cx.issue('copy_if', output.cols(channel), result.cols(start + channel), ok)
    for tile in (*sources, time, left, right, horizontal, top, bottom, vertical, result):
        cx.release(tile)


def build(m: TextureSpec, G=1) -> _conv.Kernel:
    cx = _conv.Context(G)
    widths = (m.frames + 1, 7 * m.frames * m.height * m.width, m.frames, 3, 1, 2, 1, 3, 1, 3, 2, 1, 1)
    for index, (name, width) in enumerate(zip(BINDING.reads + BINDING.writes, widths, strict=True)):
        dtype = nl.int32 if name in ('layers', 'loop', 'mask', 'frames', 'valid') else nl.float32
        cx.fields[name] = cx.temp(1 if index < 5 else m.samples, width, dtype)
    has_bytes = any(m.byte)
    lut = cx.temp(1, 256) if has_bytes else None
    if has_bytes:
        table = np.broadcast_to(np.arange(256, dtype=np.float32) / 255, cx.shapes[lut.slot]).copy()
    emit(cx, m, lut)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 13 + int(has_bytes)

    @nki.jit
    def kernel(times, pixels, layers, clock, loop, uv, mask):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (times, pixels, layers, clock, loop, uv, mask)
        for index in range(7):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        if has_bytes:
            nisa.dma_copy(dst=slots[13], src=_conv.shared_constant(table))
        _execute(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in range(7, 13)]
        for index in range(6):
            nisa.dma_copy(dst=outputs[index], src=slots[index + 7])
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:7], (np.float32, np.float32, np.int32, np.float32, np.int32,
                                             np.float32, np.int32))


def sample_texture_sequence(*args, **kwargs):
    spec, data = bind(*args, **kwargs)
    if data.mask.size:
        data = build(spec).simulate(data)
    return SequenceSample(*(getattr(data, name) for name in BINDING.writes))
