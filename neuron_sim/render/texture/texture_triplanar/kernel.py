"""World-space triplanar projection and normal mapping on resident mip chains."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.render.texture.texture_mip_sample import kernel as mip
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding, make_data_class


class TriplanarSample(NamedTuple):
    uv: np.ndarray
    weights: np.ndarray
    rgb: np.ndarray
    world_normal: np.ndarray
    sampled: np.ndarray
    applied: np.ndarray


BINDING = Binding('texture_triplanar', ('textures', 'texid', 'normal_texid', 'position', 'normal', 'scale',
                                        'sharpness', 'lod', 'valid'), TriplanarSample._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)


def bind(layout, textures, texid, normal_texid, position, normal, scale, sharpness, lod, valid):
    shape = valid.shape
    if position.shape != (*shape, 3) or normal.shape != position.shape or normal_texid.shape != shape:
        raise ValueError('expected matching surface vectors and normal texture IDs')
    if normal.dtype != np.float32 or normal_texid.dtype.kind not in 'iu':
        raise TypeError('expected float32 normals and integer IDs')
    spec, packed = mip.bind(layout, textures, texid, position[..., :2], lod, valid)
    if normal_texid.dtype.itemsize > 4 or normal_texid.dtype == np.uint32:
        normal_texid = normal_texid.clip(0 if normal_texid.dtype.kind == 'u' else -2147483648, 2147483647)

    def surface(value):
        array = np.asarray(value, dtype=np.float32)
        if array.shape not in ((), shape):
            raise ValueError('expected scalar or per-surface scale and sharpness')
        return np.broadcast_to(array, shape)

    outputs = [np.empty((*shape, *tail), np.float32 if tail else bool)
               for tail in ((3, 2), (3,), (3,), (3,), (), ())]
    return spec, _Data(shape[0], np.float32, packed.textures, packed.texid, normal_texid, position, normal,
                       surface(scale), surface(sharpness), lod, valid, *outputs)


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'log':
            nisa.activation(dst=_conv._view(slots, dest), data=_conv._view(slots, left), op=nl.log)
        elif kind == 'max_cols':
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, left), op=nl.max, axis=(3,))
        else:
            mip._execute(slots, (instruction,))


def emit(cx, model, metadata, lut):
    fields, count = cx.fields, model.samples
    scratch = []

    def keep(tile):
        scratch.append(tile)
        return tile

    def release():
        while scratch:
            cx.release(scratch.pop())

    def op(kind, left, right=None):
        if kind not in ('finite', 'log', 'weight', 'max_cols', 'min_cols', 'sum_cols'):
            return keep(cx.binary(kind, left, right))
        result = keep(cx.temp(count, 1 if kind.endswith('_cols') else left.shape[1]))
        cx.ops.append((kind, result.ref(), left.ref(), right.ref() if right is not None else None))
        cx.instructions['Scalar' if kind in ('finite', 'log') else 'Vector'] += 1
        return result

    def choose(mask, value, fallback):
        return keep(cx.select(mask, value, fallback))

    def positive(value):
        return op('lt', op('scale', value, -1.), 0.)

    def sign(value):
        return op('offset', op('scale', op('lt', value, 0.), -2.), 1.)

    def inverse(value):
        return keep(emit_recip(cx, choose(positive(value), value, 1.)))

    def unit(vector):
        square = op('sum_cols', op('mul', vector, vector))
        factor = keep(emit_rsqrt(cx, choose(positive(square), square, 1.)))
        is_unit = op('le', op('abs', op('offset', square, -1.)), 0.)
        cx.issue('copy_if', factor, square, is_unit)
        return op('weight', vector, factor)

    def nonzero(vector):
        return positive(op('max_cols', op('abs', vector)))

    normal, scale, exponent = (fields[name] for name in ('normal', 'scale', 'sharpness'))
    coords = op('weight', fields['position'], scale)
    active = op('mul', fields['valid'], op('min_cols', op('finite', normal)))
    for mask in (nonzero(normal), op('min_cols', op('finite', coords)), op('finite', fields['lod']),
                 op('finite', exponent), positive(exponent), positive(op('abs', scale))):
        cx.issue('mul', active, active, mask)
    side = cx.binary('copy', sign(normal))
    orientation = cx.binary('copy', sign(scale))
    direction = keep(cx.temp(count, 3))
    uv, weights = fields['uv'], fields['weights']
    projected = keep(cx.temp(count, 6))
    for axis in range(3):
        cx.issue('copy', direction.cols(axis), choose(active, normal.cols(axis), 0.))
        horizontal = op('mul', side.cols(axis), coords.cols((axis + 1) % 3))
        for component, value in enumerate((horizontal, coords.cols((axis + 2) % 3))):
            cx.issue('copy', projected.cols(2 * axis + component), choose(active, value, 0.))
    small = choose(op('lt', op('abs', projected), 2.**23), projected, 0.)
    rounded = keep(cx.temp(count, 6, nl.int32))
    cx.issue('copy', rounded, small)
    floor = op('sub', rounded, op('greater', rounded, small))
    cx.issue('sub', uv, small, floor)
    raw = op('abs', direction)
    peak = op('max_cols', raw)
    scaled = op('weight', direction, inverse(peak))
    for axis in range(3):
        maximal = op('le', op('sub', peak, raw.cols(axis)), 0.)
        cx.issue('copy_if', scaled.cols(axis), side.cols(axis), op('mul', maximal, active))
    geometric = cx.binary('copy', unit(scaled))
    magnitude = op('abs', scaled)
    present = positive(magnitude)
    interior = op('mul', present, op('lt', magnitude, 1.))
    logs = op('log', choose(interior, magnitude, 1.))
    powers = keep(emit_exp(cx, op('weight', logs, choose(active, exponent, 1.))))
    powers = choose(present, choose(interior, powers, 1.), 0.)
    total = op('sum_cols', powers)
    factor = choose(op('le', total, 1.), op('fill', total, 1.), inverse(total))
    cx.issue('copy', weights, op('weight', powers, factor))
    release()

    queries = {'textures': fields['textures']}
    for name, width, dtype in (('uv', 2, nl.float32), ('lod', 1, nl.float32), ('texid', 1, nl.int32),
                               ('valid', 1, nl.int32), ('rgb', 3, nl.float32), ('sampled', 1, nl.int32)):
        queries[name] = cx.temp(6 * count, width, dtype)

    def block(name, index):
        return queries[name].rows(index * count, count)

    for axis in range(3):
        enabled = positive(weights.cols(axis))
        for index, name in ((axis, 'texid'), (axis + 3, 'normal_texid')):
            cx.issue('copy', block('texid', index), fields[name])
            cx.issue('copy', block('uv', index), uv.cols(2 * axis, 2))
            cx.issue('copy', block('lod', index), fields['lod'])
            cx.issue('copy', block('valid', index), enabled)
    release()
    cx.fields = queries
    mip.emit(cx, mip.TextureSpec(model.layout, 6 * count), metadata, lut)
    cx.fields = fields
    for name in ('uv', 'lod', 'texid', 'valid'):
        cx.release(queries[name])

    rgb, world, sampled, applied = (fields[name] for name in BINDING.writes[2:])
    for output in (rgb, world, sampled, applied):
        cx.issue('fill', output, output, 0.)
    for axis in range(3):
        weight = weights.cols(axis)
        cx.issue('add', rgb, rgb, op('weight', block('rgb', axis), weight))
        cx.issue('add', sampled, sampled, block('sampled', axis))
        encoded = block('rgb', axis + 3)
        finite = op('finite', encoded)
        local = op('offset', op('scale', choose(finite, encoded, .5), 2.), -1.)
        usable = op('mul', block('sampled', axis + 3), op('min_cols', finite))
        cx.issue('mul', usable, usable, nonzero(local))
        cx.issue('add', applied, applied, usable)
        pole = side.cols(axis)
        offset = keep(cx.temp(count, 3))
        cx.issue('fill', offset.cols(axis), offset.cols(axis), 0.)
        cx.issue('mul', offset.cols((axis + 1) % 3), op('mul', local.cols(0), pole), orientation)
        cx.issue('mul', offset.cols((axis + 2) % 3), local.cols(1), orientation)
        projection = op('sum_cols', op('mul', offset, geometric))
        denominator = op('offset', op('abs', geometric.cols(axis)), 1.)
        bisector = op('copy', geometric)
        cx.issue('add', bisector.cols(axis), geometric.cols(axis), pole)
        correction = op('weight', op('weight', bisector, projection), inverse(denominator))
        rotated = op('sub', offset, correction)
        mapped = unit(op('add', rotated, op('weight', geometric, local.cols(2))))
        fallback = op('le', usable, 0.)
        for channel in range(3):
            cx.issue('copy_if', mapped.cols(channel), geometric.cols(channel), fallback)
        cx.issue('add', world, world, op('weight', mapped, weight))
        release()
    cx.issue('ge', sampled, sampled, 1.)
    cx.issue('ge', applied, applied, 1.)
    cx.issue('mul', applied, applied, nonzero(world))
    blended = unit(world)
    cx.issue('copy', world, geometric)
    for channel in range(3):
        cx.issue('copy_if', world.cols(channel), blended.cols(channel), applied)
    release()
    for tile in (side, orientation, geometric, queries['rgb'], queries['sampled']):
        cx.release(tile)


def build(m: mip.TextureSpec, G=1):
    if m.samples < 1:
        raise ValueError('expected at least one surface per physical tile')
    cx = _conv.Context(G)
    levels, size = [], 0
    for chain in m.layout:
        for height, width, _ in chain:
            levels.extend((width, height, size))
            size += height * width
    cx.fields['textures'] = cx.temp(1, max(1, 3 * size))
    for name in BINDING.reads[1:] + BINDING.writes:
        width = 6 if name == 'uv' else 3 if name in ('position', 'normal', 'weights', 'rgb', 'world_normal') else 1
        integer = name in ('texid', 'normal_texid', 'valid', 'sampled', 'applied')
        cx.fields[name] = cx.temp(m.samples, width, nl.int32 if integer else nl.float32)
    has_levels = bool(levels)
    has_bytes = any(byte for chain in m.layout for _, _, byte in chain)
    metadata = cx.temp(1, len(levels)) if has_levels else None
    lut = cx.temp(1, 256) if has_bytes else None
    if has_levels:
        table = np.broadcast_to(np.asarray(levels, np.float32), cx.shapes[metadata.slot]).copy()
    if has_bytes:
        codes = np.broadcast_to(np.arange(256, dtype=np.float32) / 255, cx.shapes[lut.slot]).copy()
    emit(cx, m, metadata, lut)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 15 + int(has_levels) + int(has_bytes)

    @nki.jit
    def kernel(textures, texid, normal_texid, position, normal, scale, sharpness, lod, valid):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (textures, texid, normal_texid, position, normal, scale, sharpness, lod, valid)
        for index in range(9):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        if has_levels:
            nisa.dma_copy(dst=slots[15], src=_conv.shared_constant(table))
        if has_bytes:
            nisa.dma_copy(dst=slots[16], src=_conv.shared_constant(codes))
        execute_ops(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in range(9, 15)]
        for index in range(6):
            nisa.dma_copy(dst=outputs[index], src=slots[9 + index])
        return tuple(outputs)

    inputs = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:9])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:9], inputs)


def sample_texture_triplanar(layout, textures, texid, normal_texid, position, normal, scale, sharpness, lod, valid):
    spec, data = bind(layout, textures, texid, normal_texid, position, normal, scale, sharpness, lod, valid)
    if valid.size:
        data = build(spec).simulate(data)
    return TriplanarSample(*(getattr(data, name) for name in BINDING.writes))
