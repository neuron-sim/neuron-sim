"""Anisotropic midpoint filtering of runtime RGB atlas rectangles on trn2."""

from dataclasses import dataclass
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives import prim_recip
from neuron_sim.render.texture.texture_sample import kernel as texture_sample
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('texture_anisotropic', ('atlas', 'layout', 'texid', 'uv', 'duvdx', 'duvdy', 'valid'),
                  ('rgb', 'sampled'))
_Data = make_data_class(BINDING.reads + BINDING.writes)
MATERIAL_BINDING = Binding('material_anisotropic', ('atlas', 'layout', 'channels', 'matid', 'uv', 'duvdx',
                                                  'duvdy', 'valid'), ('values', 'texid', 'sampled'))
_MaterialData = make_data_class(MATERIAL_BINDING.reads + MATERIAL_BINDING.writes)
_MODES = ('clamp', 'mirror', 'repeat')
_CHANNEL = 10
_STRIDE = 8


@dataclass(frozen=True)
class TextureSpec:
    pixels: int
    textures: int
    levels: int
    samples: int
    modes: tuple
    max_samples: int
    materials: int | None = None


def bind(atlas, layout, texid, uv, duvdx, duvdy, valid, *, modes=('clamp', 'clamp'), max_samples=16):
    shape = texid.shape
    vectors = (uv, duvdx, duvdy)
    if not shape or valid.shape != shape or any(vector.shape != (*shape, 2) for vector in vectors):
        raise ValueError('expected matching sample shapes and final UV pairs')
    if texid.dtype.kind not in 'iu' or valid.dtype != np.bool_ or any(v.dtype != np.float32 for v in vectors):
        raise TypeError('expected integer IDs, boolean validity and float32 vectors')
    if isinstance(max_samples, bool) or not isinstance(max_samples, (int, np.integer)) or not 1 <= max_samples <= 16:
        raise ValueError('max_samples must be an integer from 1 to 16')
    if len(modes) != 2 or any(mode not in ('clamp', 'repeat', 'mirror') for mode in modes):
        raise ValueError('expected two atlas address modes')
    offsets, size = [], 0
    for image in atlas:
        if image.ndim != 3 or image.shape[-1] != 3 or not image.size:
            raise ValueError('expected nonempty RGB atlas levels')
        if image.dtype != np.uint8 and image.dtype.kind != 'f':
            raise TypeError('expected uint8 or floating atlas')
        offsets.append(size)
        size += image.size // 3
    table = np.zeros((max(1, len(layout)), max(1, len(atlas)), _STRIDE), np.float32)
    for index, chain in enumerate(layout):
        if not 0 < len(chain) <= len(atlas):
            raise ValueError('expected a nonempty chain within atlas levels')
        for level, (top, left, height, width) in enumerate(chain):
            rows, cols = atlas[level].shape[:2]
            if min(top, left) < 0 or min(height, width) <= 0 or top + height > rows or left + width > cols:
                raise ValueError('rectangle outside atlas level')
            table[index, level] = (width, height, left, top, cols, offsets[level], len(chain) - 1,
                                   1 / 255 if atlas[level].dtype == np.uint8 else 1)
    pixels = np.concatenate([image.ravel() for image in atlas], dtype=np.float32) if size else np.zeros(1, np.float32)
    if texid.dtype.itemsize > 4 or texid.dtype == np.uint32:
        texid = texid.clip(0 if texid.dtype.kind == 'u' else -2147483648, 2147483647)
    spec = TextureSpec(pixels.size, len(layout), table.shape[1], prod(shape[1:]), tuple(modes), int(max_samples))
    data = _Data(shape[0], np.float32, np.broadcast_to(pixels, (shape[0], pixels.size)),
                 np.broadcast_to(table.ravel(), (shape[0], table.size)), texid, *vectors, valid,
                 np.empty((*shape, 3), np.float32), np.empty(shape, bool))
    return spec, data


def bind_material(atlas, layout, bindings, constants, matid, uv, duvdx, duvdy, valid, *, max_samples=16):
    """Pack static channel descriptors; material selection and transforms remain device operations."""
    spec, data = bind(atlas, layout, matid, uv, duvdx, duvdy, valid, max_samples=max_samples)
    count = len(bindings)
    if constants.shape != (count, 3, 3) or any(len(row) != 3 for row in bindings):
        raise ValueError('expected three bindings and three constant triples per material')
    table = np.zeros((max(count, 1), 3, _CHANNEL), np.float32)
    table[:, :, 0] = -1
    table[:count, :, 7:] = constants
    for material, row in enumerate(bindings):
        for channel, binding in enumerate(row):
            if binding is None:
                continue
            index, scale, offset, modes = binding
            if not 0 <= index < len(layout) or len(modes) != 2:
                raise ValueError('invalid texture index or address modes')
            table[material, channel, :7] = (index, *scale, *offset, *map(_MODES.index, modes))
    shape = (*matid.shape, 3)
    model = TextureSpec(spec.pixels, spec.textures, spec.levels, spec.samples * 3, (), spec.max_samples, count)
    return model, _MaterialData(data.nenv, np.float32, data.atlas, data.layout,
                                np.broadcast_to(table.ravel(), (data.nenv, table.size)), data.texid,
                                uv, duvdx, duvdy, valid, np.empty((*shape, 3), np.float32),
                                np.empty(shape, np.intp), np.empty(shape, bool))


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind in ('sqrt', 'log'):
            nisa.activation(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                            op=nl.sqrt if kind == 'sqrt' else nl.log, engine=nisa.engine.gpsimd)
        elif kind in ('max', 'min'):
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.maximum if kind == 'max' else nl.minimum,
                               engine=nisa.vector_engine)
        elif kind == 'channels':
            src = _conv._view(slots, left)
            dst = slots[dest[0]].reshape((*src.shape[:3], 3))
            nisa.tensor_copy(dst=dst, src=src.broadcast(3, 3), engine=nisa.vector_engine)
        elif kind == 'expand':
            dst = _conv._view(slots, dest)
            nisa.tensor_copy(dst=dst, src=_conv._view(slots, left).broadcast(3, dst.shape[3]),
                             engine=nisa.vector_engine)
        else:
            texture_sample._execute(slots, (instruction,))


def emit(cx, model, taps):
    """Keep one row per query, expanding only the quadrature work over tap columns."""
    fields = cx.fields
    material = model.materials is not None
    rgb, sampled = fields['values' if material else 'rgb'], fields['sampled']
    cx.issue('fill', rgb, rgb, 0.)
    cx.issue('fill', sampled, sampled, 0.)
    if not material and not model.textures:
        return
    scratch = []

    def temp(shape, dtype=nl.float32):
        tile = cx.temp(*shape, dtype)
        scratch.append(tile)
        return tile

    def retain(*live):
        for tile in scratch:
            if tile not in live:
                cx.release(tile)
        scratch[:] = live

    def op(kind, left, right=None):
        shape = left.shape
        if kind in ('sum_cols', 'min_cols'):
            shape = (left.shape[0], 1)
        if kind == 'expand':
            shape = taps.shape
        dst = temp(shape)
        if kind in ('sqrt', 'log', 'max', 'min', 'finite', 'clamp', 'expand', 'lookup'):
            engine = {'sqrt': 'GpSimd', 'log': 'GpSimd', 'finite': 'Scalar', 'lookup': 'GpSimd'}.get(kind, 'Vector')
            cx.instructions[engine] += cx.G if kind == 'lookup' else 1
            if kind == 'lookup':
                left, right = right, left
            cx.ops.append((kind, dst.ref(), left.ref(), right.ref() if isinstance(right, _conv.Tile) else right))
        else:
            cx.issue(kind, dst, left, right)
        return dst

    def select(mask, yes, no=0.):
        result = cx.select(mask, yes, no)
        scratch.append(result)
        return result

    def read(table, address, offset):
        indices = temp(address.shape, nl.uint32)
        cx.issue('offset', indices, address, float(offset))
        return op('lookup', indices, table)

    def mul(first, second):
        return op('mul', first, second)

    def add(first, second):
        return op('add', first, second)

    def sub(first, second):
        return op('sub', first, second)

    def sqrt(value):
        positive = op('greater', value, op('fill', value, 0.))
        return select(positive, op('sqrt', select(positive, value, 1.)))

    def norm(first, second):
        length = sqrt(add(mul(first, first), mul(second, second)))
        return select(op('le', op('abs', second), 0.), op('abs', first), length)

    def inverse(value):
        safe = select(op('le', value, 0.), op('fill', value, 1.), value)
        result = prim_recip.emit_recip(cx, safe, seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)
        scratch.append(result)
        return result

    def floor(value):
        rounded = temp(value.shape, nl.int32)
        cx.issue('copy', rounded, value)
        return sub(rounded, op('greater', rounded, value))

    def expand(value):
        return op('expand', value)

    def channels(value):
        dst = temp((model.samples, 1))
        cx.ops.append(('channels', dst.ref(), value.ref(), None))
        cx.instructions['Vector'] += 1
        return dst

    ids = fields['matid' if material else 'texid']
    count = model.materials if material else model.textures
    ok = mul(fields['valid'], mul(op('ge', ids, 0.), op('lt', ids, float(count))))
    vectors = []
    for name in ('uv', 'duvdx', 'duvdy'):
        finite = op('finite', fields[name])
        ok = mul(ok, op('min_cols', finite))
        vectors.append(select(finite, fields[name]))
    modes = model.modes
    if material:
        def descriptor(index):
            return read(fields['channels'], address, index)

        start = channels(op('scale', select(ok, op('copy', ids)), float(3 * _CHANNEL)))
        address = add(start, fields['channel_offsets'])
        ids = descriptor(0)
        usable = channels(ok)
        missing = mul(usable, op('lt', ids, 0.))
        for component in range(3):
            cx.issue('copy_if', rgb.cols(component), descriptor(7 + component), missing)
        cx.issue('fill', fields['texid'], fields['texid'], -1.)
        if not model.textures:
            retain()
            return
        ok = mul(usable, op('ge', ids, 0.))
        modes = (descriptor(5), descriptor(6))
        transformed = [temp((model.samples, 2)) for _ in vectors]
        for axis in range(2):
            scale = descriptor(1 + axis)
            for index, vector in enumerate(vectors):
                value = mul(channels(vector.cols(axis)), scale)
                if index == 0:
                    value = add(value, descriptor(3 + axis))
                finite = op('finite', value)
                ok = mul(ok, finite)
                cx.issue('copy', transformed[index].cols(axis), select(finite, value))
        vectors = transformed
        retain(ids, ok, *modes, *vectors)
    uv, dx, dy = vectors
    base = op('scale', select(ok, op('copy', ids)), float(model.levels * _STRIDE))
    width, height, last = (read(fields['layout'], base, index) for index in (0, 1, 6))
    jacobian = [mul(vector.cols(axis), extent) for vector in (dx, dy) for axis, extent in enumerate((width, height))]
    magnitude = op('fill', width, 1.)
    for component in jacobian:
        ok = mul(ok, op('finite', component))
        magnitude = op('max', magnitude, op('abs', component))
    scale = select(ok, op('mask_bits', magnitude, 0x7f800000), 1.)
    scale = op('min', scale, op('fill', scale, 2.**126))
    factor = inverse(scale)
    ux, vx, uy, vy = (mul(select(ok, component), factor) for component in jacobian)
    uu, vv = add(mul(ux, ux), mul(uy, uy)), add(mul(vx, vx), mul(vy, vy))
    plus, minus = add(ux, vy), sub(ux, vy)
    skew, shear = sub(vx, uy), add(vx, uy)
    delta = sub(mul(plus, minus), mul(skew, shear))
    cross = add(mul(plus, shear), mul(skew, minus))
    gap = norm(delta, cross)
    major_squared = op('scale', add(add(uu, vv), gap), .5)
    major = sqrt(major_squared)
    determinant = op('abs', sub(mul(ux, vy), mul(uy, vx)))
    minor = select(op('le', gap, 0.), major, mul(determinant, inverse(major)))
    aligned = mul(op('le', op('abs', cross), 0.), op('le', op('abs', mul(ux, uy)), 0.))
    aligned = mul(aligned, op('le', op('abs', mul(vx, vy)), 0.))
    extent_u, extent_v = add(op('abs', ux), op('abs', uy)), add(op('abs', vx), op('abs', vy))
    major = select(aligned, op('max', extent_u, extent_v), major)
    minor = select(aligned, op('min', extent_u, extent_v), minor)
    major, minor = mul(major, scale), mul(minor, scale)
    ok = mul(ok, mul(op('finite', major), op('finite', minor)))
    major = select(ok, major)
    short = op('max', select(ok, minor), op('fill', minor, 1.))
    diagonal = add(gap, op('abs', delta))
    horizontal = op('ge', delta, 0.)
    unit = inverse(norm(diagonal, cross))
    axes = (select(horizontal, diagonal, cross), select(horizontal, cross, diagonal))
    spans = [select(ok, mul(mul(mul(axis, unit), major), inverse(extent)))
             for axis, extent in zip(axes, (width, height), strict=True)]
    retain(uv, base, last, short, factor, major_squared, determinant, *spans, ok, *((ids, *modes) if material else ()))
    lower = op('fill', short, 0.)
    for number in range(1, model.levels):
        lower = add(lower, op('ge', short, 2.**number))
    lower = op('min', lower, last)
    mantissa = mul(short, inverse(op('mask_bits', short, 0x7f800000)))
    fractional = op('scale', op('log', mantissa), float(np.log2(np.e)))
    interpolate = mul(op('greater', last, lower), op('greater', mantissa, op('fill', mantissa, 1.)))
    fraction = expand(select(interpolate, fractional))
    upper = op('min', last, op('offset', lower, 1.))
    descriptors = [add(base, op('scale', number, float(_STRIDE))) for number in (lower, upper)]
    radius = mul(taps, expand(factor))
    threshold = op('max', mul(radius, radius), mul(taps, expand(determinant)))
    active = op('greater', expand(major_squared), threshold)
    active = op('max', active, op('le', taps, 0.))
    reciprocal = inverse(op('sum_cols', active))
    offsets = op('offset', mul(op('offset', taps, .5), expand(reciprocal)), -.5)
    coords = []
    repeats = []
    for axis, mode in enumerate(modes):
        value = add(expand(uv.cols(axis)), mul(expand(spans[axis]), offsets))
        finite = op('finite', value)
        ok = mul(ok, op('min_cols', select(active, finite, 1.)))
        value = select(finite, value)
        if material:
            repeat = expand(op('ge', mode, 2.))
            clamp = expand(op('lt', mode, 1.))
            repeats.append(repeat)
            phase = select(repeat, value, op('scale', value, .5))
            phase = select(op('lt', op('abs', phase), 2.**23), phase)
            phase = sub(phase, floor(phase))
            mirror = op('scale', op('min', phase, op('offset', op('neg', phase), 1.)), 2.)
            value = select(clamp, op('clamp', value, 1.), select(repeat, phase, mirror))
        elif mode == 'clamp':
            value = op('clamp', value, 1.)
        else:
            if mode == 'mirror':
                value = op('scale', value, .5)
            value = select(op('lt', op('abs', value), 2.**23), value)
            value = sub(value, floor(value))
            if mode == 'mirror':
                value = op('scale', op('min', value, op('offset', op('neg', value), 1.)), 2.)
        coords.append(value)
    cx.issue('copy', sampled, ok)
    if material:
        cx.issue('copy', fields['texid'], select(ok, ids, -1.))
    active = mul(active, expand(ok))
    retain(*descriptors, *coords, active, reciprocal, fraction, *repeats)

    def axis_indices(coord, size, mode):
        position = op('offset', mul(coord, size), -.5)
        limit = op('offset', size, -1.)
        if material or mode != 'repeat':
            clipped = op('min', limit, op('clamp', position, float(model.pixels)))
            position = select(mode, position, clipped) if material else clipped
        left = floor(position)
        weight = sub(position, left)
        right = op('offset', left, 1.)
        if material or mode == 'repeat':
            left = select(op('lt', left, 0.), limit, left)
            edge = select(mode, op('fill', right, 0.), limit) if material else op('fill', right, 0.)
            right = select(op('greater', right, limit), edge, right)
            weight = select(op('greater', size, op('fill', size, 1.)), weight)
        else:
            right = op('min', right, limit)
        return left, right, weight

    def blend(first, second, weight):
        return add(mul(first, op('offset', op('neg', weight), 1.)), mul(second, weight))

    def bilinear(descriptor):
        live = tuple(scratch)
        width, height, left, top, stride, origin, gain = (
            expand(read(fields['layout'], descriptor, index)) for index in (0, 1, 2, 3, 4, 5, 7))
        addressing = repeats if material else modes
        col0, col1, horizontal = axis_indices(coords[0], width, addressing[0])
        row0, row1, vertical = axis_indices(coords[1], height, addressing[1])
        addresses = []
        for row in (row0, row1):
            start = add(add(origin, mul(add(top, row), stride)), left)
            addresses.extend(select(active, op('scale', add(start, col), 3.)) for col in (col0, col1))
        colors = []
        for channel in range(3):
            retain(*live, *addresses, horizontal, vertical, gain, *colors)
            values = [mul(read(fields['atlas'], address, channel), gain) for address in addresses]
            colors.append(blend(blend(*values[:2], horizontal), blend(*values[2:], horizontal), vertical))
        retain(*live, *colors)
        return colors

    fine, coarse = map(bilinear, descriptors)
    for channel in range(3):
        color = blend(fine[channel], coarse[channel], fraction)
        color = select(op('le', fraction, 0.), fine[channel], color)
        average = mul(op('sum_cols', select(active, color)), reciprocal)
        cx.issue('copy_if', rgb.cols(channel), average, sampled)
    retain()


def build(m: TextureSpec, G=1) -> _conv.Kernel:
    if m.samples < 1:
        raise ValueError('a physical tile requires at least one sample')
    cx = _conv.Context(G)
    cx.fields['atlas'] = cx.temp(1, m.pixels)
    cx.fields['layout'] = cx.temp(1, max(1, m.textures) * m.levels * _STRIDE)
    if m.materials is not None:
        return _build_material(cx, m)
    for name, width in zip(BINDING.reads[2:] + BINDING.writes, (1, 2, 2, 2, 1, 3, 1), strict=True):
        dtype = nl.int32 if name in ('texid', 'valid', 'sampled') else nl.float32
        cx.fields[name] = cx.temp(m.samples, width, dtype)
    taps = cx.temp(m.samples, m.max_samples)
    indices = np.broadcast_to(np.arange(m.max_samples, dtype=np.float32), cx.shapes[taps.slot]).copy()
    emit(cx, m, taps)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 10

    @nki.jit
    def kernel(atlas, layout, texid, uv, duvdx, duvdy, valid):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (atlas, layout, texid, uv, duvdx, duvdy, valid)
        for index in range(7):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        nisa.dma_copy(dst=slots[9], src=_conv.shared_constant(indices))
        _execute(slots, ops)
        rgb = nl.ndarray(shapes[7], nl.float32, buffer=nl.shared_hbm)
        sampled = nl.ndarray(shapes[8], nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=rgb, src=slots[7])
        nisa.dma_copy(dst=sampled, src=slots[8])
        return rgb, sampled

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:7], (np.float32, np.float32, np.int32, np.float32, np.float32,
                                             np.float32, np.int32))


def _build_material(cx, model):
    binding = MATERIAL_BINDING
    cx.fields['channels'] = cx.temp(1, max(model.materials, 1) * 3 * _CHANNEL)
    for name, width in zip(binding.reads[3:], (1, 2, 2, 2, 1), strict=True):
        cx.fields[name] = cx.temp(model.samples // 3, width, nl.int32 if width == 1 else nl.float32)
    cx.fields['values'] = cx.temp(model.samples, 3)
    cx.fields['texid'] = cx.temp(model.samples, 1, nl.int32)
    cx.fields['sampled'] = cx.temp(model.samples, 1, nl.int32)
    taps = cx.temp(model.samples, model.max_samples)
    offsets = cx.temp(model.samples, 1)
    cx.fields['channel_offsets'] = offsets
    indices = np.broadcast_to(np.arange(model.max_samples, dtype=np.float32), cx.shapes[taps.slot]).copy()
    channels = np.arange(model.samples, dtype=np.float32)[:, None] % 3 * _CHANNEL
    starts = np.broadcast_to(channels, cx.shapes[offsets.slot]).copy()
    emit(cx, model, taps)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 13

    @nki.jit
    def kernel(atlas, layout, channels, matid, uv, duvdx, duvdy, valid):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (atlas, layout, channels, matid, uv, duvdx, duvdy, valid)
        for index in range(8):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        nisa.dma_copy(dst=slots[11], src=_conv.shared_constant(indices))
        nisa.dma_copy(dst=slots[12], src=_conv.shared_constant(starts))
        _execute(slots, ops)
        values = nl.ndarray(shapes[8], nl.float32, buffer=nl.shared_hbm)
        texid = nl.ndarray(shapes[9], nl.int32, buffer=nl.shared_hbm)
        sampled = nl.ndarray(shapes[10], nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=values, src=slots[8])
        nisa.dma_copy(dst=texid, src=slots[9])
        nisa.dma_copy(dst=sampled, src=slots[10])
        return values, texid, sampled

    return _conv.Kernel(binding.segment, binding.reads, binding.writes, cx.G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:8], (np.float32, np.float32, np.float32, np.int32, np.float32,
                                             np.float32, np.float32, np.int32))


def sample_material_anisotropic(atlas, layout, bindings, constants, matid, uv, duvdx, duvdy, valid, *, max_samples=16):
    spec, data = bind_material(atlas, layout, bindings, constants, matid, uv, duvdx, duvdy, valid,
                               max_samples=max_samples)
    if matid.size:
        data = build(spec).simulate(data)
    return data.values, data.texid, data.sampled


def sample_texture_anisotropic(atlas, layout, texid, uv, duvdx, duvdy, valid, *, modes=('clamp', 'clamp'),
                               max_samples=16):
    spec, data = bind(atlas, layout, texid, uv, duvdx, duvdy, valid, modes=modes, max_samples=max_samples)
    if texid.size:
        data = build(spec).simulate(data)
    return data.rgb, data.sampled
