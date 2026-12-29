"""World-space reflection and Schlick lighting from runtime cubemap levels."""

from collections import namedtuple
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.render.texture.texture_mip_sample import kernel as mip
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('render_env_specular', ('normal', 'view', 'roughness', 'metallic', 'base_rgb', 'valid', 'levels'),
                  ('reflected', 'lod', 'specular', 'diffuse_weight', 'sampled'))
_Data = make_data_class(BINDING.reads + BINDING.writes)
EnvSpecular = namedtuple('EnvSpecular', BINDING.writes)


def bind(normal, view, roughness, metallic, base_rgb, valid, levels):
    shape = valid.shape
    if not shape or any(field.shape != (*shape, 3) for field in (normal, view, base_rgb)):
        raise ValueError('expected (E,...) mask and matching world vectors and RGB')
    if roughness.shape != shape or metallic.shape != shape:
        raise ValueError('expected per-pixel roughness and metallic')
    fields = normal, view, roughness, metallic, base_rgb
    if valid.dtype != np.bool_ or any(field.dtype != np.float32 for field in fields):
        raise TypeError('expected boolean mask and float32 pixel inputs')
    levels = () if levels is None else tuple(levels)
    for cube in levels:
        if cube.ndim != 4 or cube.shape != (6, cube.shape[1], cube.shape[1], 3) or not cube.size:
            raise ValueError('expected nonempty (6,N,N,3) cubemap levels')
        if cube.dtype != np.uint8 and cube.dtype.kind != 'f':
            raise TypeError('expected float or uint8 cubemap')
    chain = tuple((*cube.shape[1:3], cube.dtype == np.uint8) for cube in levels)
    pixels = [face.reshape(-1) for faces in zip(*levels, strict=True) for face in faces]
    packed = np.concatenate(pixels, dtype=np.float32) if pixels else np.zeros(1, np.float32)
    data = _Data(shape[0], np.float32, *fields, valid, np.broadcast_to(packed, (shape[0], packed.size)),
                 np.empty_like(normal), np.empty_like(roughness), np.empty_like(normal), np.empty_like(normal),
                 np.empty_like(valid))
    return mip.TextureSpec((chain,) * 6 if chain else (), prod(shape[1:])), data


def emit(cx, model, metadata, lut):
    fields, count = cx.fields, model.samples
    op = cx.binary
    resident = set(range(len(cx.shapes))) - cx.free

    def retain(*tiles):
        keep = resident.union(tile.slot for tile in tiles)
        for slot in set(range(len(cx.shapes))) - cx.free - keep:
            rows, width = cx.shapes[slot][2:]
            cx.release(_conv.Tile(slot, 0, rows, 0, width))

    def custom(kind, source, arg=None):
        result = cx.temp(*source.shape)
        cx.ops.append((kind, result.ref(), source.ref(), arg.ref() if isinstance(arg, _conv.Tile) else arg))
        cx.instructions['Scalar' if kind == 'finite' else 'Vector'] += 1
        return result

    def all_channels(flags):
        result = cx.temp(count, 1)
        cx.issue('min_cols', result, flags)
        return result

    def dot(left, right):
        terms = op('mul', left, right)
        total = op('add', terms.cols(0), terms.cols(1))
        cx.issue('add', total, total, terms.cols(2))
        cx.release(terms)
        return total

    active = op('copy', fields['valid'])
    for name in ('roughness', 'metallic', 'base_rgb'):
        flags = custom('finite', fields[name])
        good = all_channels(flags) if name == 'base_rgb' else flags
        cx.issue('mul', active, active, good)
    retain(active)

    def unit(vector):
        flags = custom('finite', vector)
        cx.issue('mul', active, active, all_channels(flags))
        vector = cx.select(flags, vector, 0.)
        magnitude = op('abs', vector)
        largest = op('copy', magnitude.cols(0))
        for index in (1, 2):
            component = magnitude.cols(index)
            larger = op('greater', component, largest)
            cx.issue('copy_if', largest, component, larger)
            cx.release(larger)
        cx.release(magnitude)
        zero = op('le', largest, 0.)
        cx.issue('copy_if', active, op('fill', zero, 0.), zero)
        safe = cx.select(zero, op('fill', zero, 1.), largest)
        factor = cx.select(op('lt', safe, 2.**-64), op('fill', safe, 2.**64), 1.)
        cx.issue('copy_if', factor, op('fill', safe, 2.**-64), op('ge', safe, 2.**64))
        scaled = custom('weight', vector, factor)
        inverse = emit_recip(cx, op('mul', safe, factor))
        scaled = custom('weight', scaled, inverse)
        for index in range(3):
            component = vector.cols(index)
            smaller = op('greater', safe, op('abs', component))
            sign = cx.select(op('lt', component, 0.), op('fill', safe, -1.), 1.)
            exact = cx.select(smaller, scaled.cols(index), sign)
            cx.issue('copy', scaled.cols(index), exact)
        length2 = cx.select(active, dot(scaled, scaled), 1.)
        inverse_length = emit_rsqrt(cx, length2)
        cx.issue('copy_if', inverse_length, op('fill', safe, 1.), op('le', length2, 1.))
        return custom('weight', scaled, inverse_length)

    surface = unit(fields['normal'])
    retain(active, surface)
    eye = unit(fields['view'])
    retain(active, surface, eye)
    cosine = dot(surface, eye)
    ray = fields['reflected']
    reflection = op('sub', custom('weight', surface, op('scale', cosine, 2.)), eye)
    cx.issue('fill', ray, ray, 0.)
    for index in range(3):
        cx.issue('copy_if', ray.cols(index), reflection.cols(index), active)
    lod = fields['lod']
    rough = cx.select(active, custom('clamp', fields['roughness'], 1.), 0.)
    cx.issue('scale', lod, rough, float(len(model.layout[0]) - 1 if model.layout else 0))
    retain(active, cosine)

    horizontal, vertical, depth = (ray.cols(index) for index in range(3))
    absolute = op('abs', ray)
    use_y = op('greater', absolute.cols(1), absolute.cols(0))
    major = cx.select(use_y, absolute.cols(1), absolute.cols(0))
    use_z = op('greater', absolute.cols(2), major)
    cx.issue('copy_if', major, absolute.cols(2), use_z)
    component = cx.select(use_y, vertical, horizontal)
    cx.issue('copy_if', component, depth, use_z)
    negative = op('lt', component, 0.)
    face = op('scale', use_y, 2.)
    cx.issue('copy_if', face, op('fill', face, 4.), use_z)
    cx.issue('add', face, face, negative)
    across = cx.select(negative, depth, op('neg', depth))
    cx.issue('copy_if', across, horizontal, use_y)
    cx.issue('copy_if', across, cx.select(negative, op('neg', horizontal), horizontal), use_z)
    down = cx.select(use_y, cx.select(negative, op('neg', depth), depth), op('neg', vertical))
    cx.issue('copy_if', down, op('neg', vertical), use_z)
    inverse = emit_recip(cx, cx.select(active, major, 1.))
    uv = cx.temp(count, 2)
    for index, coord in enumerate((across, down)):
        cx.issue('mul', uv.cols(index), coord, inverse)
    cx.issue('offset', uv, uv, 1.)
    cx.issue('scale', uv, uv, .5)
    light = cx.temp(count, 3)
    sampled = fields['sampled']
    retain(active, cosine, light, face, uv)
    cx.fields = dict(textures=fields['levels'], texid=face, uv=uv, lod=lod, valid=active, rgb=light, sampled=sampled)
    mip.emit(cx, model, metadata, lut)
    cx.fields = fields
    cx.issue('mul', sampled, sampled, all_channels(custom('finite', light)))
    retain(active, cosine, light)

    def complement(value):
        return op('offset', op('neg', value), 1.)

    metal = custom('clamp', fields['metallic'], 1.)
    base = custom('clamp', fields['base_rgb'], 1.)
    dielectric = complement(metal)
    grazing = complement(custom('clamp', cosine, 1.))
    square = op('mul', grazing)
    fifth = op('mul', op('mul', square), grazing)
    floor = op('scale', dielectric, .04)
    for index in range(3):
        retain(active, light, dielectric, base, metal, floor, fifth)
        initial = op('add', floor, op('mul', base.cols(index), metal))
        fresnel = op('add', initial, op('mul', complement(initial), fifth))
        specular = op('mul', light.cols(index), fresnel)
        diffuse = op('mul', complement(fresnel), dielectric)
        for name, value, mask in (('specular', specular, sampled), ('diffuse_weight', diffuse, active)):
            output = fields[name].cols(index)
            cx.issue('fill', output, output, 0.)
            cx.issue('copy_if', output, value, mask)
    retain()


def build(m, G=1):
    if m.samples < 1:
        raise ValueError('expected at least one pixel')
    cx = _conv.Context(G)
    descriptors, size = [], 0
    for chain in m.layout:
        for height, width, _ in chain:
            descriptors.extend((width, height, size))
            size += height * width
    for name in BINDING.reads + BINDING.writes:
        if name == 'levels':
            cx.fields[name] = cx.temp(1, max(1, 3 * size))
        else:
            width = 1 if name in ('roughness', 'metallic', 'valid', 'lod', 'sampled') else 3
            cx.fields[name] = cx.temp(m.samples, width, nl.int32 if name in ('valid', 'sampled') else nl.float32)
    has_map = bool(descriptors)
    has_bytes = any(byte for chain in m.layout for _, _, byte in chain)
    metadata = cx.temp(1, len(descriptors)) if has_map else None
    lut = cx.temp(1, 256) if has_bytes else None
    if has_map:
        table = np.broadcast_to(np.asarray(descriptors, np.float32), cx.shapes[metadata.slot]).copy()
    if has_bytes:
        codes = np.broadcast_to(np.arange(256, dtype=np.float32) / 255, cx.shapes[lut.slot]).copy()
    emit(cx, m, metadata, lut)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 12 + int(has_map) + int(has_bytes)

    @nki.jit
    def kernel(normal, view, roughness, metallic, base_rgb, valid, levels):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (normal, view, roughness, metallic, base_rgb, valid, levels)
        for index in range(7):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        if has_map:
            nisa.dma_copy(dst=slots[12], src=_conv.shared_constant(table))
        if has_bytes:
            nisa.dma_copy(dst=slots[13], src=_conv.shared_constant(codes))
        mip._execute(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in range(7, 12)]
        for index in range(5):
            nisa.dma_copy(dst=outputs[index], src=slots[index + 7])
        return outputs[0], outputs[1], outputs[2], outputs[3], outputs[4]

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:7], (np.float32,) * 5 + (np.int32, np.float32))


def render_env_specular(normal, view, roughness, metallic, base_rgb, valid, levels):
    model, data = bind(normal, view, roughness, metallic, base_rgb, valid, levels)
    if valid.size:
        data = build(model).simulate(data)
    return EnvSpecular(*(getattr(data, name) for name in BINDING.writes))
