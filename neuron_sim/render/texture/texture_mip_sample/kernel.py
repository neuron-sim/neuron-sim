"""Explicit-LOD sampling of runtime RGB mip chains on trn2."""

from dataclasses import dataclass
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.render.texture.texture_sample import kernel as texture_sample
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('texture_mip_sample', ('textures', 'texid', 'uv', 'lod', 'valid'), ('rgb', 'sampled'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class TextureSpec:
    layout: tuple
    samples: int


def bind(layout, textures, texid, uv, lod, valid):
    shape = texid.shape
    if not shape or valid.shape != shape or lod.shape != shape or uv.shape != (*shape, 2):
        raise ValueError('expected matching sample shapes and a final UV pair')
    if texid.dtype.kind not in 'iu' or valid.dtype != np.bool_ or uv.dtype != np.float32 or lod.dtype != uv.dtype:
        raise TypeError('expected integer IDs, boolean validity and float32 UV and LOD')
    chains, pixels = [], []
    for sizes, chain in zip(layout, textures, strict=True):
        levels = []
        for (height, width), image in zip(sizes, chain, strict=True):
            if image.shape != (height, width, 3) or not image.size:
                raise ValueError('expected nonempty RGB matching the level layout')
            if image.dtype != np.uint8 and image.dtype.kind != 'f':
                raise TypeError('expected uint8 or floating RGB')
            levels.append((int(height), int(width), image.dtype == np.uint8))
            pixels.append(image.reshape(-1))
        if not levels:
            raise ValueError('expected at least one level per texture')
        chains.append(tuple(levels))
    packed = np.concatenate(pixels, dtype=np.float32) if pixels else np.zeros(1, np.float32)
    if texid.dtype.itemsize > 4 or texid.dtype == np.uint32:
        texid = texid.clip(0 if texid.dtype.kind == 'u' else -2147483648, 2147483647)
    data = _Data(shape[0], np.float32, np.broadcast_to(packed, (shape[0], packed.size)), texid, uv, lod, valid,
                 np.empty((*shape, 3), np.float32), np.empty(shape, bool))
    return TextureSpec(tuple(chains), prod(shape[1:])), data


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'minimum' or kind == 'weight':
            source = _conv._view(slots, left)
            operand = _conv._view(slots, right)
            if kind == 'weight':
                operand = operand.broadcast(3, 3)
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=source, data2=operand,
                               op=nl.multiply if kind == 'weight' else nl.minimum, engine=nisa.vector_engine)
        else:
            texture_sample._execute(slots, (instruction,))


def emit(cx, model, metadata, lut):
    """Gather two level descriptors, then filter their independent RGB footprints."""
    fields = cx.fields
    count = model.samples
    rgb, sampled = fields['rgb'], fields['sampled']
    cx.issue('fill', sampled, sampled, 0.)
    cx.issue('fill', rgb, rgb, 0.)
    if not model.layout:
        return

    def issue(kind, dst, src, arg=None):
        cx.ops.append((kind, dst.ref(), src.ref(), arg.ref() if isinstance(arg, _conv.Tile) else arg))
        engine = {'finite': 'Scalar', 'lookup': 'GpSimd'}.get(kind, 'Vector')
        cx.instructions[engine] += cx.G if kind == 'lookup' else 1

    def split(position):
        rounded = cx.temp(count, 1, nl.int32)
        cx.issue('copy', rounded, position)
        lower = cx.binary('greater', rounded, position)
        cx.issue('sub', lower, rounded, lower)
        cx.release(rounded)
        cx.issue('sub', position, position, lower)
        return lower, position

    def gather(table, address):
        indices = cx.temp(count, 3, nl.uint32)
        for channel in range(3):
            cx.issue('offset', indices.cols(channel), address, float(channel))
        values = cx.temp(count, 3)
        issue('lookup', values, table, indices)
        cx.release(indices)
        return values

    def blend(first, second, fraction):
        complement = cx.binary('scale', fraction, -1.)
        cx.issue('offset', complement, complement, 1.)
        issue('weight', first, first, complement)
        issue('weight', second, second, fraction)
        cx.issue('add', first, first, second)
        cx.release(complement)
        cx.release(second)
        return first

    finite = cx.temp(count, 2)
    issue('finite', finite, fields['uv'])
    ok = cx.temp(count, 1)
    cx.issue('min_cols', ok, finite)
    coords = cx.select(finite, fields['uv'], 0.)
    issue('clamp', coords, coords, 1.)
    cx.release(finite)
    finite = cx.temp(count, 1)
    issue('finite', finite, fields['lod'])
    cx.issue('mul', ok, ok, finite)
    cx.issue('mul', ok, ok, fields['valid'])
    lod = cx.select(finite, fields['lod'], 0.)
    cx.release(finite)
    base, level = cx.temp(count, 1), cx.temp(count, 1)
    cx.issue('fill', base, base, 0.)
    cx.issue('fill', level, level, 0.)
    pixels = fields['textures']
    if lut is not None:
        pixels = cx.binary('copy', pixels)
    start = offset = 0
    for index, chain in enumerate(model.layout):
        match, candidate = cx.temp(count, 1), cx.temp(count, 1)
        issue('equal', match, fields['texid'], index)
        cx.issue('mul', match, match, ok)
        cx.issue('add', sampled, sampled, match)
        issue('clamp', candidate, lod, float(len(chain) - 1))
        cx.issue('copy_if', level, candidate, match)
        cx.issue('fill', candidate, candidate, float(start))
        cx.issue('copy_if', base, candidate, match)
        cx.release(candidate)
        cx.release(match)
        start += len(chain)
        for height, width, byte in chain:
            length = height * width * 3
            if byte:
                codes = cx.temp(1, length, nl.uint32)
                image = pixels.cols(offset, length)
                cx.issue('copy', codes, image)
                issue('lookup', image, lut, codes)
                cx.release(codes)
            offset += length
    cx.release(ok)
    cx.release(lod)
    lower, fraction = split(level)
    cx.issue('add', lower, lower, base)
    cx.release(base)
    integral = cx.binary('le', fraction, 0.)
    upper = cx.binary('offset', lower, 1.)
    cx.issue('copy_if', upper, lower, integral)
    max_extent = max(max(height, width) for chain in model.layout for height, width, _ in chain)

    def axis(coord, size):
        position = cx.binary('mul', coord, size)
        cx.issue('offset', position, position, -.5)
        issue('clamp', position, position, float(max_extent - 1))
        limit = cx.binary('offset', size, -1.)
        issue('minimum', position, position, limit)
        left, weight = split(position)
        right = cx.binary('offset', left, 1.)
        issue('minimum', right, right, limit)
        cx.release(limit)
        return left, right, weight

    def bilinear(number):
        cx.issue('scale', number, number, 3.)
        info = gather(metadata, number)
        cx.release(number)
        width, height, origin = (info.cols(index) for index in range(3))
        left, right, horizontal = axis(coords.cols(0), width)
        top, bottom, vertical = axis(coords.cols(1), height)
        rows = []
        for row in (top, bottom):
            cx.issue('mul', row, row, width)
            cx.issue('add', row, row, origin)
            pair = []
            for column in (left, right):
                address = cx.binary('add', row, column)
                cx.issue('scale', address, address, 3.)
                pair.append(gather(pixels, address))
                cx.release(address)
            rows.append(blend(*pair, horizontal))
            cx.release(row)
        result = blend(*rows, vertical)
        for tile in (info, left, right, horizontal, vertical):
            cx.release(tile)
        return result

    fine, coarse = bilinear(lower), bilinear(upper)
    if lut is not None:
        cx.release(pixels)
    for channel in range(3):
        cx.issue('copy_if', coarse.cols(channel), rgb.cols(channel), integral)
    cx.release(integral)
    color = blend(fine, coarse, fraction)
    for channel in range(3):
        cx.issue('copy_if', rgb.cols(channel), color.cols(channel), sampled)
    for tile in (color, coords, fraction):
        cx.release(tile)


def build(m: TextureSpec, G=1) -> _conv.Kernel:
    if m.samples < 1:
        raise ValueError('a physical tile requires at least one sample')
    cx = _conv.Context(G)
    levels, size = [], 0
    for chain in m.layout:
        for height, width, _byte in chain:
            levels.extend((width, height, size))
            size += height * width
    cx.fields['textures'] = cx.temp(1, max(3 * size, 1))
    for name, width, dtype in (('texid', 1, nl.int32), ('uv', 2, nl.float32), ('lod', 1, nl.float32),
                               ('valid', 1, nl.int32), ('rgb', 3, nl.float32), ('sampled', 1, nl.int32)):
        cx.fields[name] = cx.temp(m.samples, width, dtype)
    has_bytes = any(byte for chain in m.layout for _, _, byte in chain)
    metadata = cx.temp(1, len(levels)) if levels else None
    lut = cx.temp(1, 256) if has_bytes else None
    emit(cx, m, metadata, lut)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    has_levels = bool(levels)
    cx.instructions['DMA'] = 7 + int(has_levels) + int(has_bytes)
    if has_levels:
        table = np.broadcast_to(np.asarray(levels, np.float32), shapes[7]).copy()
    if has_bytes:
        codes = np.broadcast_to(np.arange(256, dtype=np.float32) / 255, shapes[8]).copy()

    @nki.jit
    def kernel(textures, texid, uv, lod, valid):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        nisa.dma_copy(dst=slots[0], src=textures)
        nisa.dma_copy(dst=slots[1], src=texid)
        nisa.dma_copy(dst=slots[2], src=uv)
        nisa.dma_copy(dst=slots[3], src=lod)
        nisa.dma_copy(dst=slots[4], src=valid)
        if has_levels:
            nisa.dma_copy(dst=slots[7], src=_conv.shared_constant(table))
        if has_bytes:
            nisa.dma_copy(dst=slots[8], src=_conv.shared_constant(codes))
        _execute(slots, ops)
        rgb = nl.ndarray(shapes[5], nl.float32, buffer=nl.shared_hbm)
        sampled = nl.ndarray(shapes[6], nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=rgb, src=slots[5])
        nisa.dma_copy(dst=sampled, src=slots[6])
        return rgb, sampled

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:5], (np.float32, np.int32, np.float32, np.float32, np.int32))


def sample_texture_mip(layout, textures, texid, uv, lod, valid):
    spec, data = bind(layout, textures, texid, uv, lod, valid)
    if texid.size:
        data = build(spec).simulate(data)
    return data.rgb, data.sampled
