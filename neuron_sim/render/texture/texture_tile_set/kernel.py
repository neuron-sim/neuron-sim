"""Sparse UV tile sampling with runtime footprints and independent mip chains."""

from dataclasses import dataclass
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip
from neuron_sim.render.texture.texture_mip_sample import kernel as texture_mip_sample
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('texture_tile_set', ('textures', 'tiles', 'uv', 'offsets', 'weights', 'lod', 'valid', 'default'),
                  ('rgb', 'ids', 'trace', 'fallback'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class TextureSpec:
    layout: tuple
    samples: int
    taps: int
    capacity: int


def bind(layout, textures, tiles, uv, offsets, weights, lod, valid, default, *, capacity=None):
    """Pack raw inputs; reserve extra sparse slots for tiles sharing a texture."""
    shape = valid.shape
    if not shape or uv.shape != (*shape, 2) or lod.shape != shape or np.shape(default) != (3,):
        raise ValueError('expected matching sample shapes, UV pairs and RGB default')
    if weights.shape[:-1] != shape or not weights.shape[-1] or offsets.shape != (*weights.shape, 2):
        raise ValueError('expected a nonempty weighted footprint')
    if valid.dtype != np.bool_ or any(array.dtype != np.float32 for array in (uv, offsets, weights, lod)):
        raise TypeError('expected boolean validity and float32 samples')
    capacity = max(1, len(layout), len(tiles)) if capacity is None else capacity
    if capacity < max(1, len(tiles)):
        raise ValueError('insufficient tile capacity')
    table = np.zeros((capacity, 3), np.int32)
    for slot, ((col, row), texid) in enumerate(tiles.items()):
        if any(np.asarray(value).dtype.kind not in 'iu' for value in (col, row, texid)):
            raise TypeError('expected integer tile coordinates and texture IDs')
        if not 0 <= texid < len(layout):
            raise ValueError('tile index outside texture table')
        if max(abs(int(col)), abs(int(row))) >= 2**24:
            raise ValueError('tile coordinates must have distinct float32 neighbors')
        table[slot] = col, row, int(texid) + 1
    chains, pixels = [], []
    for sizes, chain in zip(layout, textures, strict=True):
        levels = []
        for (height, width), image in zip(sizes, chain, strict=True):
            if image.shape != (height, width, 3) or not image.size:
                raise ValueError('expected nonempty RGB matching level layout')
            if image.dtype.kind != 'f' and image.dtype != np.uint8:
                raise TypeError('expected floating or uint8 RGB')
            levels.append((int(height), int(width), image.dtype == np.uint8))
            pixels.append(image.reshape(-1))
        if not levels:
            raise ValueError('empty mip chain')
        chains.append(tuple(levels))
    packed = np.concatenate(pixels, dtype=np.float32) if pixels else np.zeros(3, np.float32)
    nenv = shape[0]
    slots = (*weights.shape, 2, 4)
    data = _Data(nenv, np.float32, np.broadcast_to(packed, (nenv, packed.size)),
                 np.broadcast_to(table, (nenv, *table.shape)), uv, offsets, weights, lod, valid,
                 np.broadcast_to(np.asarray(default, np.float32), (nenv, 3)), np.empty((*shape, 3), np.float32),
                 np.empty(slots, np.int32), np.empty(slots, np.float32), np.empty(slots, bool))
    return TextureSpec(tuple(chains), prod(shape[1:]), weights.shape[-1], capacity), data


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'expand':
            dst, src = _conv._view(slots, dest), _conv._view(slots, left)
            if src.shape[2] == 1 and dst.shape[2] > 1:
                src = src.broadcast(2, dst.shape[2])
            if src.shape[3] == 1 and dst.shape[3] > 1:
                src = src.broadcast(3, dst.shape[3])
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
        elif kind == 'lanes':
            dst, src = slots[dest[0]], slots[left[0]]
            shape = (128, src.shape[1], src.shape[2] * src.shape[3])
            nisa.tensor_copy(dst=dst.reshape((*shape, 8)), src=src.reshape((*shape, 1)).broadcast(3, 8),
                             engine=nisa.vector_engine)
        elif kind == 'axis':
            dst, src = slots[dest[0]], slots[left[0]]
            nisa.tensor_copy(dst=dst.reshape((128, dst.shape[1], src.shape[2], 1)),
                             src=src[:, :, :, right:right + 1], engine=nisa.vector_engine)
        elif kind == 'same':
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.equal, engine=nisa.vector_engine)
        else:
            texture_mip_sample._execute(slots, (instruction,))


def emit(cx, model, metadata, patterns, lut):
    """Work in parallel over samples, then over all (tap, side, corner) lanes."""
    fields = cx.fields
    samples, taps = model.samples, model.taps
    depth = max(map(len, model.layout), default=1)
    lanes = taps * 8
    binary = cx.binary
    resident = set(range(len(cx.shapes))) - cx.free

    def retain(*tiles):
        keep = resident.union(tile.slot for tile in tiles)
        for slot in set(range(len(cx.shapes))) - cx.free - keep:
            rows, width = cx.shapes[slot][2:]
            cx.release(_conv.Tile(slot, 0, rows, 0, width))

    def issue(kind, dst, src, arg=None):
        cx.ops.append((kind, dst.ref(), src.ref(), arg.ref() if isinstance(arg, _conv.Tile) else arg))
        engine = {'finite': 'Scalar', 'lookup': 'GpSimd'}.get(kind, 'Vector')
        cx.instructions[engine] += cx.G if kind == 'lookup' else 1
        return dst

    def expand(src, width=lanes):
        return issue('expand', cx.temp(samples, width), src)

    def repeat(src):
        return issue('lanes', cx.temp(samples, lanes), src)

    def finite(src):
        return issue('finite', cx.temp(*src.shape), src)

    def same(first, second):
        return issue('same', cx.temp(*first.shape), first, second)

    def complement(value):
        result = binary('scale', value, -1.)
        cx.issue('offset', result, result, 1.)
        return result

    def split(value):
        rounded = cx.temp(*value.shape, nl.int32)
        cx.issue('copy', rounded, value)
        base = binary('greater', rounded, value)
        cx.issue('sub', base, rounded, base)
        cx.release(rounded)
        return base, binary('sub', value, base)

    def reduce(kind, value):
        result = cx.temp(samples, 1)
        cx.issue(kind, result, value)
        return result

    def resolve(coords):
        result = binary('fill', coords[0], 0.)
        raw = fields['tiles'].cols(2)
        valid = binary('ge', raw, 1.)
        upper = binary('le', raw, float(len(model.layout)))
        cx.issue('mul', valid, valid, upper)
        codes = binary('mul', raw, valid)
        for slot in range(model.capacity):
            entry = fields['tiles'].rows(slot, 1)
            horizontal, vertical = (expand(entry.cols(index)) for index in range(2))
            code = expand(codes.rows(slot, 1))
            hit = same(coords[0], horizontal)
            other = same(coords[1], vertical)
            cx.issue('mul', hit, hit, other)
            cx.issue('mul', hit, hit, code)
            cx.issue('add', result, result, hit)
            for tile in (horizontal, vertical, code, hit, other):
                cx.release(tile)
        for tile in (valid, upper, codes):
            cx.release(tile)
        return result

    def gather(table, address, offset):
        indices = cx.temp(samples, lanes, nl.uint32)
        cx.issue('offset', indices, address, float(offset))
        value = issue('lookup', cx.temp(samples, lanes), table, indices)
        cx.release(indices)
        return value

    def descriptor(code, level, components):
        address = binary('scale', code, float(depth))
        cx.issue('add', address, address, level)
        cx.issue('scale', address, address, 5.)
        result = [gather(metadata, address, index) for index in components]
        cx.release(address)
        return result

    weights = fields['weights']
    total = reduce('sum_cols', weights)
    ok = binary('mul', finite(fields['lod']), fields['valid'])
    for check in (finite(total), binary('greater', total, binary('fill', total, 0.)),
                  reduce('min_cols', binary('ge', weights, 0.))):
        cx.issue('mul', ok, ok, check)
    origins, local = [], []
    for axis in range(2):
        point = issue('axis', cx.temp(samples, taps), fields['offsets'], axis)
        cx.issue('add', point, point, expand(fields['uv'].cols(axis), taps))
        good = finite(point)
        allowed = binary('add', good, binary('le', weights, 0.))
        cx.issue('mul', ok, ok, reduce('min_cols', binary('ge', allowed, 1.)))
        origin, fraction = split(cx.select(good, point, 0.))
        origins.append(repeat(origin))
        local.append(repeat(fraction))
    retain(*origins, *local, ok, total)
    safe = cx.select(ok, total, 1.)
    scale = cx.select(binary('lt', safe, 2.**-126), binary('fill', safe, 2.**24), 1.)
    denominator = binary('mul', safe, scale)
    numerator = binary('mul', cx.select(expand(ok, taps), weights, 0.), expand(scale, taps))
    inverse = prim_recip.emit_recip(cx, denominator, seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)
    mass = binary('mul', numerator, expand(inverse, taps))
    cx.issue('copy_if', mass, binary('fill', mass, 1.), same(numerator, expand(denominator, taps)))
    mass = repeat(mass)
    retain(*origins, *local, ok, mass)
    owner = resolve(origins)
    present = binary('ge', owner, 1.)
    lod = cx.select(ok, fields['lod'], 0.)
    issue('clamp', lod, lod, float(depth - 1))
    lower, fraction = split(lod)
    side, right, bottom, first = (expand(patterns.rows(index, 1)) for index in range(4))
    level = binary('add', expand(lower), side)
    issue('clamp', level, level, float(depth - 1))
    share = cx.select(side, expand(fraction), expand(complement(fraction)))
    sizes = descriptor(owner, level, (0, 1, 3, 4))
    retain(*origins, *local, mass, present, level, share, *sizes, right, bottom, first)
    target, indices, factors = [], [], []
    for axis, corner in enumerate((right, bottom)):
        position = binary('mul', cx.select(present, local[axis], 0.), sizes[axis])
        cx.issue('offset', position, position, -.5)
        base, frac = split(position)
        factors.append(cx.select(corner, frac, complement(frac)))
        index = binary('add', base, corner)
        indices.append(index)
        delta = binary('sub', complement(binary('greater', sizes[axis], index)), binary('lt', index, 0.))
        target.append(binary('add', origins[axis], delta))
        retain(*origins, *local, mass, present, level, share, *sizes, bottom, first, *target, *indices, *factors)
    part = binary('mul', binary('mul', mass, share), binary('mul', *factors))
    trace = fields['trace']
    cx.issue('mul', trace, mass, first)
    cx.issue('copy_if', trace, part, present)
    code = binary('mul', resolve(target), present)
    active = binary('greater', trace, binary('fill', trace, 0.))
    cx.issue('mul', code, code, active)
    cx.issue('offset', fields['ids'], code, -1.)
    missing = binary('le', code, 0.)
    cx.issue('mul', fields['fallback'], missing, active)
    retain(active, missing, code, level, *sizes, *indices)
    width, height, start = descriptor(code, level, (0, 1, 2))
    max_extent = max((max(rows, cols) for chain in model.layout for rows, cols, _ in chain), default=1)
    direct = binary('mul', same(sizes[0], width), same(sizes[1], height))

    def edge(index, size, inverse, extent):
        center = binary('mul', binary('offset', index, .5), inverse)
        scaled = binary('mul', center, extent)
        cx.issue('offset', scaled, scaled, -.5)
        cx.issue('copy_if', scaled, index, direct)
        limit = binary('offset', extent, -1.)
        cx.issue('copy_if', scaled, limit, binary('lt', index, 0.))
        scaled = cx.select(binary('greater', size, index), scaled, 0.)
        issue('clamp', scaled, scaled, float(max_extent))
        issue('minimum', scaled, scaled, limit)
        left, fraction = split(scaled)
        right = binary('offset', left, 1.)
        issue('minimum', right, right, limit)
        cx.issue('copy_if', right, left, direct)
        return left, right, fraction

    left, right, horizontal = edge(indices[0], sizes[0], sizes[2], width)
    retain(active, missing, width, height, start, direct, indices[1], sizes[1], sizes[3], left, right, horizontal)
    top, bottom, vertical = edge(indices[1], sizes[1], sizes[3], height)
    retain(active, missing, width, start, left, right, horizontal, top, bottom, vertical)
    pixels = fields['textures']
    if lut is not None:
        pixels = binary('copy', pixels)
        offset = 0
        for chain in model.layout:
            for rows, cols, byte in chain:
                length = rows * cols * 3
                if byte:
                    codes = cx.temp(1, length, nl.uint32)
                    image = pixels.cols(offset, length)
                    cx.issue('copy', codes, image)
                    issue('lookup', image, lut, codes)
                    cx.release(codes)
                offset += length
    addresses = []
    for row in (top, bottom):
        line = binary('add', binary('mul', row, width), start)
        for col in (left, right):
            address = binary('add', line, col)
            cx.issue('scale', address, address, 3.)
            addresses.append(address)
    retain(active, missing, horizontal, vertical, pixels, *addresses)

    def blend(first, second, fraction):
        inverse = complement(fraction)
        cx.issue('mul', first, first, inverse)
        cx.issue('mul', second, second, fraction)
        cx.issue('add', first, first, second)
        cx.release(second)
        cx.release(inverse)
        return first

    for channel in range(3):
        colors = [gather(pixels, address, channel) for address in addresses]
        value = blend(blend(*colors[:2], horizontal), blend(*colors[2:], horizontal), vertical)
        default = expand(fields['default'].cols(channel))
        cx.issue('copy_if', value, default, missing)
        safe = cx.select(active, value, 0.)
        cx.issue('mul', safe, safe, trace)
        cx.issue('sum_cols', fields['rgb'].cols(channel), safe)
        for tile in (value, default, safe):
            cx.release(tile)
    retain()


def build(model: TextureSpec, G=1):
    cx = _conv.Context(G)
    samples, taps = model.samples, model.taps
    depth = max(map(len, model.layout), default=1)
    levels = [(1, 1, 0, 1., 1.)] * depth
    size = 0
    for chain in model.layout:
        for height, width, _ in chain:
            levels.append((width, height, size, 1. / width, 1. / height))
            size += width * height
        levels.extend([levels[-1]] * (depth - len(chain)))
    dims = ((1, max(3, size * 3)), (model.capacity, 3), (samples, 2), (samples * taps, 2), (samples, taps),
            (samples, 1), (samples, 1), (1, 3), (samples, 3), *((samples, taps * 8),) * 3)
    for name, shape in zip(BINDING.reads + BINDING.writes, dims, strict=True):
        dtype = nl.int32 if name in ('tiles', 'valid', 'ids', 'fallback') else nl.float32
        cx.fields[name] = cx.temp(*shape, dtype)
    metadata = cx.temp(1, len(levels) * 5)
    patterns = cx.temp(4, taps * 8)
    has_bytes = any(byte for chain in model.layout for _, _, byte in chain)
    lut = cx.temp(1, 256) if has_bytes else None
    emit(cx, model, metadata, patterns, lut)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    table = np.broadcast_to(np.asarray(levels, np.float32).reshape(-1), shapes[12]).copy()
    flags = [[(lane >> bit) & 1 for lane in range(8)] * taps for bit in (2, 0, 1)]
    flags.append([1, 0, 0, 0, 0, 0, 0, 0] * taps)
    masks = np.broadcast_to(np.asarray(flags, np.float32), shapes[13]).copy()
    if has_bytes:
        codes = np.broadcast_to(np.arange(256, dtype=np.float32) / 255, shapes[14]).copy()
    cx.instructions['DMA'] = 14 + int(has_bytes)

    @nki.jit
    def kernel(textures, tiles, uv, offsets, weights, lod, valid, default):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (textures, tiles, uv, offsets, weights, lod, valid, default)
        for index in range(8):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        nisa.dma_copy(dst=slots[12], src=_conv.shared_constant(table))
        nisa.dma_copy(dst=slots[13], src=_conv.shared_constant(masks))
        if has_bytes:
            nisa.dma_copy(dst=slots[14], src=_conv.shared_constant(codes))
        _execute(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in range(8, 12)]
        for index in range(4):
            nisa.dma_copy(dst=outputs[index], src=slots[index + 8])
        return outputs[0], outputs[1], outputs[2], outputs[3]

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:8], (np.float32, np.int32, *([np.float32] * 4), np.int32, np.float32))


def sample_texture_tile_set(layout, textures, tiles, uv, offsets, weights, lod, valid, default):
    spec, data = bind(layout, textures, tiles, uv, offsets, weights, lod, valid, default)
    if valid.size:
        data = build(spec).simulate(data)
    return data.rgb, data.ids, data.trace, data.fallback
