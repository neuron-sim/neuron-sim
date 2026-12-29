"""Runtime material layers in a shared tangent frame, on trn2."""

from dataclasses import dataclass
from math import prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.render.texture.texture_mip_sample import kernel as mip
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('material_layer_blend',
                  ('rgb', 'roughness', 'local_normal', 'weight_texture', 'layer_valid',
                   'tangent', 'bitangent', 'normal', 'valid'),
                  ('weights', 'out_rgb', 'out_roughness', 'world_normal', 'present'))
_Data = make_data_class(BINDING.reads + ('uv',) + BINDING.writes)


class MaterialBlend(NamedTuple):
    weights: np.ndarray
    rgb: np.ndarray
    roughness: np.ndarray
    world_normal: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class BlendSpec:
    pixels: int
    layers: int
    texture: tuple = ()


def bind(rgb, roughness, local_normal, weight_texture, layer_valid, tangent, bitangent, normal, valid, *, uv=None):
    shape, layers = valid.shape, layer_valid.shape
    if not shape or layers[:-1] != shape or roughness.shape != layers:
        raise ValueError('expected pixel and layer axes')
    if rgb.shape != (*layers, 3) or local_normal.shape != rgb.shape:
        raise ValueError('expected layer triples')
    axes = tangent, bitangent, normal
    if any(axis.shape != (*shape, 3) for axis in axes):
        raise ValueError('expected frame triples')
    if valid.dtype != np.bool_ or layer_valid.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    texture = ()
    if uv is not None:
        if layers[-1] != 3 or uv.shape != (*shape, 2):
            raise ValueError('UV sampling requires three layers and a UV pair per pixel')
        if weight_texture.ndim != 3 or weight_texture.shape[-1] != 3 or not weight_texture.size:
            raise ValueError('expected nonempty RGB texture')
        if uv.dtype != np.float32 or (weight_texture.dtype != np.uint8 and weight_texture.dtype.kind != 'f'):
            raise TypeError('expected float32 UV and floating or uint8 texture')
        texture = (*weight_texture.shape[:2], weight_texture.dtype == np.uint8)
        weight_texture = np.broadcast_to(weight_texture.astype(np.float32, copy=False), (shape[0], *weight_texture.shape))
    elif weight_texture.shape != layers:
        raise ValueError('expected sampled weights per layer')
    else:
        uv = np.empty((*shape, 0), np.float32)
    if any(field.dtype != np.float32 for field in (rgb, roughness, local_normal, weight_texture, *axes)):
        raise TypeError('expected float32 material inputs')
    if not layers[-1]:
        layers = (*shape, 1)
        layer_valid = np.zeros(layers, bool)
        roughness = weight_texture = np.zeros(layers, np.float32)
        rgb = local_normal = np.zeros((*layers, 3), np.float32)
    data = _Data(shape[0], np.float32, rgb, roughness, local_normal, weight_texture, layer_valid, *axes, valid, uv,
                 np.empty(layers, np.float32), np.empty_like(normal), np.empty(shape, np.float32),
                 np.empty_like(normal), np.empty_like(valid))
    return BlendSpec(prod(shape[1:]), layers[-1], texture), data


def _sample(cx, model, lut):
    fields = cx.fields
    count = model.pixels
    height, width, _ = model.texture
    metadata = cx.temp(1, 3)
    for index, value in enumerate((width, height, 0)):
        cx.issue('fill', metadata.cols(index), metadata.cols(index), float(value))
    zero = cx.temp(count, 1)
    cx.issue('fill', zero, zero, 0.)
    sampled = cx.temp(count, 1, nl.int32)
    weights = cx.temp(count, 3)
    cx.fields = dict(textures=fields['weight_texture'], uv=fields['uv'], valid=fields['valid'],
                     texid=zero, lod=zero, rgb=weights, sampled=sampled)
    mip.emit(cx, mip.TextureSpec(((model.texture,),), count), metadata, lut)
    cx.fields = fields
    cx.release(metadata)
    cx.release(zero)
    return weights, sampled


def emit(cx, model, lut=None):
    """Blend resident layers; the optional texture sampler shares the same scratch slots."""
    fields = cx.fields
    count = model.pixels
    raw, hit = _sample(cx, model, lut) if model.texture else (fields['weight_texture'], fields['valid'])

    def finite(value):
        flags = cx.temp(*value.shape)
        cx.ops.append(('finite', flags.ref(), value.ref(), None))
        cx.instructions['Scalar'] += 1
        if value.shape[1] == 1:
            return flags
        result = cx.temp(count, 1)
        cx.issue('min_cols', result, flags)
        cx.release(flags)
        return result

    def scale(vector, factor):
        result = cx.temp(count, 3)
        cx.ops.append(('weight', result.ref(), vector.ref(), factor.ref()))
        cx.instructions['Vector'] += 1
        return result

    def squared(vector):
        squares = cx.binary('mul', vector, vector)
        total = cx.temp(count, 1)
        cx.issue('sum_cols', total, squares)
        cx.release(squares)
        return total

    def divide_by_peak(values, peak, positive):
        safe = cx.select(positive, peak, 1.)
        denominators = cx.temp(*values.shape)
        for col in range(values.shape[1]):
            cx.issue('copy', denominators.cols(col), safe)
        cx.release(safe)
        result = emit_div(cx, values, denominators)
        cx.release(denominators)
        return result

    zero = cx.temp(count, 1)
    cx.issue('fill', zero, zero, 0.)

    def unit(vector):
        ok = finite(vector)
        clean = cx.temp(count, 3)
        cx.issue('fill', clean, clean, 0.)
        for col in range(3):
            cx.issue('copy_if', clean.cols(col), vector.cols(col), ok)
        magnitude = cx.binary('abs', clean)
        cx.issue('neg', magnitude, magnitude)
        peak = cx.temp(count, 1)
        cx.issue('min_cols', peak, magnitude)
        cx.issue('neg', peak, peak)
        cx.release(magnitude)
        cx.issue('greater', ok, peak, zero)
        scaled = divide_by_peak(clean, peak, ok)
        cx.release(peak)
        cx.release(clean)
        norm2 = squared(scaled)
        safe = cx.select(ok, norm2, 1.)
        cx.release(norm2)
        inverse = emit_rsqrt(cx, safe)
        cx.release(safe)
        result = scale(scaled, inverse)
        cx.release(scaled)
        cx.release(inverse)
        return result, ok

    geometric, good = unit(fields['normal'])
    cx.issue('mul', good, good, hit)
    weights = fields['weights']
    first = cx.temp(*weights.shape)
    present = fields['present']
    cx.issue('fill', present, present, 0.)
    peak = cx.binary('copy', zero)
    for layer in range(model.layers):
        usable = cx.binary('mul', good, fields['layer_valid'].cols(layer))
        for name, width in (('rgb', 3), ('roughness', 1), ('local_normal', 3)):
            flag = finite(fields[name].cols(layer * width, width))
            cx.issue('mul', usable, usable, flag)
            cx.release(flag)
        cx.issue('greater', first.cols(layer), usable, present)
        cx.issue('add', present, present, first.cols(layer))
        value = raw.cols(layer)
        active = finite(value)
        cx.issue('mul', active, active, usable)
        cx.release(usable)
        clean = cx.select(active, value, 0.)
        cx.issue('greater', active, clean, zero)
        cx.issue('fill', weights.cols(layer), zero, 0.)
        cx.issue('copy_if', weights.cols(layer), clean, active)
        cx.issue('greater', active, clean, peak)
        cx.issue('copy_if', peak, clean, active)
        cx.release(clean)
        cx.release(active)
    cx.release(good)
    if model.texture:
        cx.release(raw)
        cx.release(hit)
    positive = cx.binary('greater', peak, zero)
    scaled = divide_by_peak(weights, peak, positive)
    cx.release(peak)
    cx.issue('copy', weights, first)
    for layer in range(model.layers):
        cx.issue('copy_if', weights.cols(layer), scaled.cols(layer), positive)
    cx.release(scaled)
    cx.release(first)
    cx.release(positive)
    total = cx.temp(count, 1)
    cx.issue('sum_cols', total, weights)
    safe = cx.select(present, total, 1.)
    inverse = emit_recip(cx, safe)
    cx.release(safe)
    color, surface = fields['out_rgb'], fields['out_roughness']
    local = cx.temp(count, 3)
    for tile in (color, surface, local):
        cx.issue('fill', tile, tile, 0.)
    for layer in range(model.layers):
        weight = weights.cols(layer)
        fraction = cx.binary('mul', weight, inverse)
        partial = cx.binary('greater', total, weight)
        cx.issue('copy', weight, present)
        cx.issue('copy_if', weight, fraction, partial)
        cx.release(fraction)
        cx.release(partial)
        active = cx.binary('greater', weight, zero)
        rough = cx.select(active, fields['roughness'].cols(layer), 0.)
        cx.issue('mul', rough, rough, weight)
        cx.issue('add', surface, surface, rough)
        cx.release(rough)
        rgb = cx.temp(count, 3)
        cx.issue('fill', rgb, rgb, 0.)
        for col in range(3):
            cx.issue('copy_if', rgb.cols(col), fields['rgb'].cols(3 * layer + col), active)
        cx.release(active)
        direction, nonzero = unit(fields['local_normal'].cols(3 * layer, 3))
        vertical = cx.select(nonzero, direction.cols(2), 1.)
        cx.issue('copy', direction.cols(2), vertical)
        cx.release(vertical)
        cx.release(nonzero)
        for dst, source in ((color, rgb), (local, direction)):
            term = scale(source, weight)
            cx.issue('add', dst, dst, term)
            cx.release(source)
            cx.release(term)
    cx.release(inverse)
    cx.release(total)
    norm2 = squared(local)
    cutoff = cx.binary('fill', norm2, 2.**-46)
    mapped = cx.binary('greater', norm2, cutoff)
    cx.release(norm2)
    cx.release(cutoff)
    world = cx.temp(count, 3)
    cx.issue('fill', world, world, 0.)
    for col, name in enumerate(('tangent', 'bitangent', 'normal')):
        axis = geometric
        if col < 2:
            axis, ok = unit(fields[name])
            cx.issue('mul', mapped, mapped, ok)
            cx.release(ok)
        term = scale(axis, local.cols(col))
        cx.issue('add', world, world, term)
        cx.release(term)
        if col < 2:
            cx.release(axis)
    direction, ok = unit(world)
    output = fields['world_normal']
    cx.issue('fill', output, output, 0.)
    for col in range(3):
        cx.issue('copy_if', geometric.cols(col), direction.cols(col), mapped)
        cx.issue('copy_if', output.cols(col), geometric.cols(col), present)
    for tile in (geometric, direction, ok, world, local, mapped, zero):
        cx.release(tile)


def build(m: BlendSpec, G=1) -> _conv.Kernel:
    if m.pixels < 1 or m.layers < 1 or (m.texture and m.layers != 3):
        raise ValueError('expected positive tile dimensions and three layers for UV sampling')
    cx = _conv.Context(G)
    reads = BINDING.reads + (('uv',) if m.texture else ())
    widths = (3 * m.layers, m.layers, 3 * m.layers, m.layers, m.layers, 3, 3, 3, 1)
    widths += ((2,) if m.texture else ()) + (m.layers, 3, 1, 3, 1)
    for name, width in zip(reads + BINDING.writes, widths, strict=True):
        dtype = nl.int32 if name in ('valid', 'layer_valid', 'present') else nl.float32
        if name == 'weight_texture' and m.texture:
            cx.fields[name] = cx.temp(1, 3 * prod(m.texture[:2]))
        else:
            cx.fields[name] = cx.temp(m.pixels, width, dtype)
    byte = bool(m.texture and m.texture[2])
    lut = cx.temp(1, 256) if byte else None
    if byte:
        lut_slot = lut.slot
        table = np.broadcast_to(np.arange(256, dtype=np.float32) / 255, cx.shapes[lut_slot]).copy()
    emit(cx, m, lut)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(reads) + len(outputs) + int(byte)

    def execute(inputs):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        if byte:
            nisa.dma_copy(dst=slots[lut_slot], src=_conv.shared_constant(table))
        mip._execute(slots, ops)
        result = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    @nki.jit
    def sampled(rgb, roughness, local_normal, weight_texture, layer_valid, tangent, bitangent, normal, valid):
        return execute((rgb, roughness, local_normal, weight_texture, layer_valid, tangent, bitangent, normal, valid))

    @nki.jit
    def textured(rgb, roughness, local_normal, weight_texture, layer_valid, tangent, bitangent, normal, valid, uv):
        return execute((rgb, roughness, local_normal, weight_texture, layer_valid, tangent, bitangent, normal, valid, uv))

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(reads)])
    return _conv.Kernel(BINDING.segment, reads, BINDING.writes, G, cx.instructions, cx.peak,
                        textured if m.texture else sampled, shapes[:len(reads)], types)


def run(rgb, roughness, local_normal, weight_texture, layer_valid, tangent, bitangent, normal, valid, *, uv=None):
    spec, data = bind(rgb, roughness, local_normal, weight_texture, layer_valid, tangent, bitangent, normal, valid, uv=uv)
    if valid.size:
        data = build(spec).simulate(data)
    return MaterialBlend(data.weights[..., :layer_valid.shape[-1]], data.out_rgb, data.out_roughness,
                         data.world_normal, data.present)
