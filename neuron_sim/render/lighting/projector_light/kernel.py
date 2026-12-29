"""Resident projector lighting, with independent pattern and PCF footprints."""

from math import prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.ray_prim import kernel as _ray_prim
from neuron_sim.primitives import prim_recip, prim_rsqrt, prim_trig
from neuron_sim.render.lighting.shadow_filter import kernel as shadow_filter
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'projector_light',
    ('pnt', 'normal', 'view', 'valid', 'base_rgb', 'mat_specular', 'mat_shininess', 'light_xpos', 'light_xmat',
     'light_projection', 'light_diffuse', 'light_specular', 'texture', 'depth', 'bias', 'light_valid'),
    ('clip', 'projected', 'uv', 'texel_rc', 'weights', 'pattern_rgb', 'visibility', 'shadow_projected',
     'shadow_texel_rc', 'passed', 'per_light', 'rgb'),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)


class ProjectorSpec(NamedTuple):
    samples: int
    lights: int
    pattern: tuple
    shadow: tuple
    byte_pattern: bool


class ProjectorLight(NamedTuple):
    clip: np.ndarray
    projected: np.ndarray
    uv: np.ndarray
    texel_rc: np.ndarray
    weights: np.ndarray
    pattern_rgb: np.ndarray
    shadow: shadow_filter.ShadowFilter
    per_light: np.ndarray
    rgb: np.ndarray


def bind(pnt, normal, view, valid, base_rgb, mat_specular, mat_shininess, *, light_xpos, light_xmat,
         light_projection, light_diffuse, light_specular, texture, depth, bias=0, light_valid=True):
    shape = valid.shape
    if not shape or any(value.shape != (*shape, 3) for value in (pnt, normal, view, base_rgb)):
        raise ValueError('expected surface vectors ending in 3')
    if mat_specular.shape != shape or mat_shininess.shape != shape:
        raise ValueError('expected one material per sample')
    if light_xpos.ndim != 3 or light_xpos.shape[0] != shape[0] or light_xpos.shape[-1] != 3:
        raise ValueError('expected light positions (E,L,3)')
    lights = light_xpos.shape[:2]
    count = lights[1]
    if light_xmat.shape != (*lights, 3, 3) or light_projection.shape not in ((count, 4, 4), (*lights, 4, 4)):
        raise ValueError('expected one rotation and projection per light')
    if light_diffuse.shape != (count, 3) or light_specular.shape != (count, 3):
        raise ValueError('expected light colors (L,3)')
    if texture.ndim != 4 or texture.shape[0] != count or texture.shape[-1] != 3 or not min(texture.shape[1:3]):
        raise ValueError('expected nonempty RGB patterns')
    if depth.ndim not in (3, 4) or depth.shape[-3] != count or not min(depth.shape[-2:]):
        raise ValueError('expected nonempty depth maps')
    light_valid = np.asarray(light_valid)
    if (valid.dtype != np.bool_ or light_valid.dtype != np.bool_
            or (texture.dtype.kind != 'f' and texture.dtype != np.uint8)):
        raise TypeError('expected boolean masks and floating or uint8 patterns')
    if any(value.dtype != np.float32 for value in (pnt, normal, view, base_rgb, mat_specular, mat_shininess,
                                                  light_xpos, light_xmat, light_projection, light_diffuse,
                                                  light_specular)):
        raise TypeError('expected float32 surfaces and lights')
    spec = ProjectorSpec(prod(shape[1:]), count, texture.shape[1:3], depth.shape[-2:], texture.dtype == np.uint8)

    def shared(value, *tail):
        return np.broadcast_to(np.asarray(value, np.float32), (*lights, *tail))

    def output(*tail, dtype=np.float32):
        return np.empty((*shape, count, *tail), dtype)

    data = _Data(shape[0], np.float32, pnt, normal, view, valid, base_rgb, mat_specular, mat_shininess,
                 light_xpos, light_xmat, shared(light_projection, 4, 4), shared(light_diffuse, 3),
                 shared(light_specular, 3), shared(texture, *spec.pattern, 3), shared(depth, *spec.shadow),
                 shared(bias), np.broadcast_to(light_valid, lights), output(4), output(dtype=bool), output(2),
                 output(4, 2, dtype=np.int32), output(4), output(3), output(), output(dtype=bool),
                 output(4, 2, dtype=np.int32), output(4, dtype=bool), output(3), np.empty_like(pnt))
    return spec, data


class _Work(_ray_prim._Work):
    def custom(self, kind, src, arg=None, *, shape=None):
        dst = self.keep(self.cx.temp(*(shape or src.shape)))
        self.cx.ops.append((kind, dst.ref(), src.ref(), arg))
        engine = {'finite': 'Scalar', 'log': 'Scalar', 'gather': 'GpSimd'}.get(kind, 'Vector')
        self.cx.instructions[engine] += self.cx.G if kind == 'gather' else 1
        return dst

    def expand(self, value):
        return self.custom('expand', value, shape=(self.cx.fields['pnt'].shape[0], value.shape[1]))

    def unit(self, vector):
        square = self.keep(_math.emit_dot3(self.cx, vector, vector))
        positive = self.op('greater', square, self.op('fill', square, 0.))
        safe = self.select(positive, square, 1.)
        factor = self.keep(prim_rsqrt.emit_rsqrt(self.cx, safe, seed=_ray_prim._exact_rsqrt_seed, steps=0))
        return self.keep(_math._scale(self.cx, self.select(positive, factor, 0.), vector)), positive

    def cosine(self, first, second):
        return self.custom('clamp', self.keep(_math.emit_dot3(self.cx, first, second)), 1.)


def _project(work, light):
    cx = work.cx
    fields = cx.fields
    matrix = fields['light_projection'].rows(light, 1)
    rotation = fields['light_xmat'].rows(light, 1)
    position = fields['light_xpos'].rows(light, 1)
    shift = work.keep(_math.emit_mat_t_vec(cx, rotation, position))
    mask = work.op('mul_rows', fields['valid'], fields['light_valid'].rows(light, 1))
    bias = work.expand(fields['bias'].rows(light, 1))
    mask = work.op('mul', mask, work.custom('finite', bias))
    clip = fields['clip'].cols(4 * light, 4)
    for axis in range(4):
        row = matrix.cols(4 * axis, 4)
        world = work.keep(_math.emit_mat_vec(cx, rotation, row.cols(0, 3)))
        translation = work.op('sub', row.cols(3), work.keep(_math.emit_dot3(cx, row.cols(0, 3), shift)))
        terms = [work.op('mul_rows', fields['pnt'].cols(col), world.cols(col)) for col in range(3)]
        cx.issue('add', clip.cols(axis), work.op('add', *terms[:2]), work.op('add', terms[2], work.expand(translation)))
        mask = work.op('mul', mask, work.custom('finite', clip.cols(axis)))
    divisor = clip.cols(3)
    mask = work.op('mul', mask, work.op('greater', divisor, work.op('fill', divisor, 0.)))
    for axis in range(3):
        inside = work.custom('lte', work.op('abs', clip.cols(axis)), divisor.ref())
        mask = work.op('mul', mask, inside)
    cx.issue('copy', fields['shadow_projected'].cols(light), mask)
    local = [work.op('mul_rows', fields['pnt'].cols(col), rotation.cols(3 * col + 2)) for col in range(3)]
    local_z = work.op('add', work.op('add', *local[:2]), work.op('sub', local[2], work.expand(shift.cols(2))))
    projected = work.op('mul', mask, work.op('lt', local_z, 0.))
    cx.issue('copy', fields['projected'].cols(light), projected)
    scale = work.select(work.op('lt', divisor, 2.**-126), work.op('fill', divisor, 2.**24), 1.)
    inverse = work.keep(prim_recip.emit_recip_or(cx, work.op('mul', divisor, scale), mask, 0.,
                                                 seed=_ray_prim._exact_seed, steps=0))
    coords = [work.op('mul', work.op('mul', work.select(mask, clip.cols(axis), 0.), scale), inverse)
              for axis in range(3)]
    cx.issue('neg', coords[1], coords[1])
    for axis in range(2):
        uv = work.op('scale', work.op('offset', coords[axis], 1.), .5)
        cx.issue('copy', fields['uv'].cols(2 * light + axis), work.select(projected, uv, 0.))
    receiver = work.op('sub', work.op('scale', work.op('offset', coords[2], 1.), .5), bias)
    work.finish(mask, projected, receiver, *coords[:2])
    return mask, projected, receiver, coords[:2]


def _sample(cx, light, size, coords, mask, receiver=None, byte_pattern=False):
    work = _Work(cx)
    height, width = size
    shadow = receiver is not None
    channels = 1 if shadow else 3
    fields = cx.fields
    table = fields['depth' if shadow else 'texture'].rows(light, 1)
    indices = fields['shadow_texel_rc' if shadow else 'texel_rc'].cols(8 * light, 8)
    addresses = work.keep(cx.temp(mask.shape[0], 4 * channels, nl.uint32))
    fractions = []
    bases = []
    for coord, extent in zip(coords, (width, height), strict=True):
        fraction = work.op('copy', coord)
        bases.append(work.keep(shadow_filter._axis(cx, fraction, extent)))
        fractions.append((work.op('offset', work.op('neg', fraction), 1.), fraction))
    weights = work.keep(cx.temp(mask.shape[0], 4))
    for tap in range(4):
        down, right = divmod(tap, 2)
        row = work.custom('clamp', work.op('offset', bases[1], float(down)), float(height - 1))
        col = work.custom('clamp', work.op('offset', bases[0], float(right)), float(width - 1))
        for axis, value in enumerate((row, col)):
            cx.issue('copy', indices.cols(2 * tap + axis), work.select(mask, value, -1.))
        address = work.op('add', work.op('scale', row, float(width)), col)
        start = work.op('scale', address, float(channels))
        for channel in range(channels):
            cx.issue('offset', addresses.cols(tap * channels + channel), start, float(channel))
        weight = work.op('mul', fractions[0][right], fractions[1][down])
        cx.issue('mul', weights.cols(tap), weight, mask)
    samples = work.custom('gather', table, addresses.ref(), shape=addresses.shape)
    if shadow:
        bits = work.op('mul', work.op('ge', samples, 0.), work.op('le', samples, 1.))
        for tap in range(4):
            test = work.custom('lte', receiver, samples.cols(tap).ref())
            cx.issue('mul', bits.cols(tap), bits.cols(tap), work.op('mul', mask, test))
        cx.issue('copy', fields['passed'].cols(4 * light, 4), bits)
        cx.issue('sum_cols', fields['visibility'].cols(light), work.op('mul', bits, weights))
    else:
        cx.issue('copy', fields['weights'].cols(4 * light, 4), weights)
        if byte_pattern:
            cx.issue('scale', samples, samples, 1. / 255.)
        color = fields['pattern_rgb'].cols(3 * light, 3)
        cx.issue('fill', color, color, 0.)
        for tap in range(4):
            weight = weights.cols(tap)
            active = work.op('greater', weight, work.op('fill', weight, 0.))
            for channel in range(3):
                value = work.select(active, samples.cols(3 * tap + channel), 0.)
                cx.issue('add', color.cols(channel), color.cols(channel), work.op('mul', weight, value))
    work.finish()


def _shade(cx, light, normal, eye, eye_valid):
    work = _Work(cx)
    fields = cx.fields
    direction = work.op('sub', work.expand(fields['light_xpos'].rows(light, 1)), fields['pnt'])
    toward, _ = work.unit(direction)
    halfway, half_valid = work.unit(work.op('add', eye, toward))
    lambert = work.cosine(normal, toward)
    highlight = work.cosine(normal, halfway)
    power = work.op('scale', fields['mat_shininess'], 128.)
    zero = work.op('fill', power, 0.)
    positive = work.op('greater', highlight, zero)
    logarithm = work.custom('log', work.select(positive, highlight, 1.))
    gloss = work.keep(prim_trig.emit_exp(cx, work.op('mul', logarithm, power)))
    gloss = work.select(positive, gloss, work.op('le', power, 0.))
    specular = work.select(work.op('mul', eye_valid, half_valid), work.op('mul', gloss, fields['mat_specular']), 0.)
    diffuse = work.op('mul_rows', fields['base_rgb'], fields['light_diffuse'].rows(light, 1))
    visibility = fields['visibility'].cols(light)
    active = work.op('mul', fields['projected'].cols(light), work.op('greater', lambert, zero))
    active = work.op('mul', active, work.op('greater', visibility, zero))
    for channel in range(3):
        shine = work.op('mul_rows', specular, fields['light_specular'].rows(light, 1).cols(channel))
        direct = work.op('add', work.op('mul', diffuse.cols(channel), lambert), shine)
        index = 3 * light + channel
        color = work.op('mul', work.op('mul', direct, visibility), fields['pattern_rgb'].cols(index))
        cx.issue('copy', fields['per_light'].cols(index), work.select(active, color, 0.))
    cx.issue('add', fields['rgb'], fields['rgb'], fields['per_light'].cols(3 * light, 3))
    work.finish()


def emit(cx, model, constants=()):
    work = _Work(cx)
    cx.issue('fill', cx.fields['rgb'], cx.fields['rgb'], 0.)
    if not model.lights:
        return
    normal, _ = work.unit(cx.fields['normal'])
    eye, eye_valid = work.unit(cx.fields['view'])
    work.finish(normal, eye, eye_valid)
    for light in range(model.lights):
        mask, projected, receiver, coords = _project(_Work(cx), light)
        _sample(cx, light, model.shadow, coords, mask, receiver)
        _sample(cx, light, model.pattern, coords, projected, byte_pattern=model.byte_pattern)
        for tile in (mask, projected, receiver, *coords):
            cx.release(tile)
        _shade(cx, light, normal, eye, eye_valid)
    for tile in (normal, eye, eye_valid):
        cx.release(tile)


def _execute(slots, ops):
    for instruction in ops:
        if instruction[0] == 'log':
            nisa.activation(dst=_conv._view(slots, instruction[1]), data=_conv._view(slots, instruction[2]), op=nl.log)
        else:
            shadow_filter._execute(slots, (instruction,))


def build(model, G=1, *, taps=False):
    """The kernel for ``model``; with ``taps`` the taps form (``shadow_filter._Taps``): no shadow map in on-chip
    memory (the patterns stay in every partition)."""
    cx = _conv.Context(G)
    samples, lights, pattern, shadow, _ = model
    reads, writes = BINDING.reads, BINDING.writes
    sizes = [(samples, width) for width in (3, 3, 3, 1, 3, 1, 1)]
    sizes.extend((lights, width) for width in (3, 9, 16, 3, 3, 3 * prod(pattern), 1 if taps else prod(shadow), 1, 1))
    sizes.extend((samples, lights * width) for width in (4, 1, 2, 8, 4, 3, 1, 1, 8, 4, 3))
    sizes.append((samples, 3))
    if not lights:
        reads, writes, sizes, taps = ('pnt',), ('rgb',), [sizes[0], sizes[-1]], False
    integer = ('valid', 'light_valid', 'projected', 'texel_rc', 'shadow_projected', 'shadow_texel_rc', 'passed')
    for name, size in zip(reads + writes, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name in integer else nl.float32)
    fetch = shadow_filter._Taps(cx, {'depth': prod(shadow)}) if taps else None
    emit(cx, model)
    cx.instructions['DMA'] = len(sizes)
    ports = shadow_filter._Ports(BINDING, cx, fetch, reads, writes)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(reads)
    targets, results = ports.targets, ports.results

    @nki.jit
    def kernel(pnt, normal=None, view=None, valid=None, base_rgb=None, mat_specular=None, mat_shininess=None,
               light_xpos=None, light_xmat=None, light_projection=None, light_diffuse=None, light_specular=None,
               texture=None, depth=None, bias=None, light_valid=None):
        inputs = (pnt, normal, view, valid, base_rgb, mat_specular, mat_shininess, light_xpos, light_xmat,
                  light_projection, light_diffuse, light_specular, texture, depth, bias, light_valid)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in zip(targets, inputs[:count], strict=True):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        outputs = [nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm) for index in results]
        for target, index in zip(outputs, results, strict=True):
            nisa.dma_copy(dst=target, src=slots[index])
        return tuple(outputs)

    return ports.kernel(_conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                                     cx.slot_bytes, kernel, shapes[:count],
                                     tuple(np.dtype(dtype) for dtype in types[:count]), reads, writes))


def projector_light(*args, **kwargs):
    model, data = bind(*args, **kwargs)
    if data.valid.size:
        data = build(model).simulate(data)
    shadow = shadow_filter.ShadowFilter(data.visibility, data.shadow_projected, data.shadow_texel_rc, data.passed)
    return ProjectorLight(data.clip, data.projected, data.uv, data.texel_rc, data.weights, data.pattern_rgb,
                          shadow, data.per_light, data.rgb)
