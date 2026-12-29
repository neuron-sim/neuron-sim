"""Resident spotlight cones, projected PCF and linear direct lighting."""

from math import pi
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.render.core.lighting_diffuse import kernel as lighting_diffuse
from neuron_sim.render.core.material_lighting import kernel as material_lighting
from neuron_sim.render.lighting.shadow_filter import kernel as shadow_filter
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('spotlight_shading', ('pnt', 'normal', 'view', 'valid', 'base_rgb', 'mat_specular',
                                       'mat_shininess', 'light_xpos', 'light_xdir', 'light_diffuse',
                                       'light_specular', 'inner_angle', 'outer_angle', 'light_matrix',
                                       'depth', 'bias', 'light_valid'),
                  ('angular', *shadow_filter.BINDING.writes, 'per_light', 'rgb'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


class SpotlightShading(NamedTuple):
    angular: np.ndarray
    shadow: shadow_filter.ShadowFilter
    per_light: np.ndarray
    rgb: np.ndarray


def bind(pnt, normal, view, valid, base_rgb, mat_specular, mat_shininess, *, light_xpos, light_xdir,
         light_diffuse, light_specular, inner_angle, outer_angle, light_matrix, depth, bias=0, light_valid=True):
    model, shadow = shadow_filter.bind(pnt, light_matrix, depth, bias, valid, light_valid=light_valid)
    lights = shadow.light_valid.shape
    if any(field.shape != pnt.shape for field in (normal, view, base_rgb)) or any(
            field.shape != valid.shape for field in (mat_specular, mat_shininess)):
        raise ValueError('expected vectors and material coefficients per surface')
    if any(field.shape != (*lights, 3) for field in (light_xpos, light_xdir)) or any(
            field.shape != (model.lights, 3) for field in (light_diffuse, light_specular)):
        raise ValueError('expected matching light poses and RGB pairs')
    if any(field.dtype != np.float32 for field in (normal, view, base_rgb, mat_specular, mat_shininess,
                                                    light_xpos, light_xdir, light_diffuse, light_specular)):
        raise TypeError('expected float32 surface and light fields')
    inner, outer = (np.broadcast_to(np.asarray(angle, np.float32), lights) for angle in (inner_angle, outer_angle))
    if any(active and not 0 <= low <= high <= 90
           for active, low, high in zip(shadow.light_valid.flat, inner.flat, outer.flat, strict=True)):
        raise ValueError('expected 0 <= inner_angle <= outer_angle <= 90 degrees')
    data = _Data(valid.shape[0], np.float32, pnt, normal, view, valid, base_rgb, mat_specular, mat_shininess,
                 light_xpos, light_xdir, np.broadcast_to(light_diffuse, light_xpos.shape),
                 np.broadcast_to(light_specular, light_xpos.shape), inner, outer, shadow.light_matrix, shadow.depth,
                 shadow.bias, shadow.light_valid, np.empty_like(shadow.visibility), shadow.visibility,
                 shadow.projected, shadow.texel_rc, shadow.passed, np.empty((*shadow.visibility.shape, 3), np.float32),
                 np.zeros_like(pnt))
    return model, data


def _limit(cx, angle):
    phase = cx.binary('scale', angle, -pi / 180)
    cx.issue('offset', phase, phase, pi / 2)
    cosine = cx.binary('sin', phase)
    cx.release(phase)
    return cosine


def _cone(cx, light, toward, distance_ok, ones, zero, edge, span):
    fields = cx.fields
    direction = cx.binary('mul_rows', ones, fields['light_xdir'].rows(light, 1))
    axis, enabled = material_lighting._unit(cx, direction, zero)
    cx.release(direction)
    cx.issue('mul', enabled, enabled, distance_ok)
    cx.issue('mul', enabled, enabled, fields['valid'])
    cx.issue('mul_rows', enabled, enabled, fields['light_valid'].rows(light, 1))
    cosine = emit_dot3(cx, toward, axis)
    cx.release(axis)
    cx.issue('neg', cosine, cosine)
    lighting_diffuse._clamp(cx, cosine, 'min', 1.)
    threshold = cx.binary('mul_rows', ones.cols(0), edge.rows(light, 1))
    cx.issue('sub', cosine, cosine, threshold)
    cx.release(threshold)
    hard = cx.binary('ge', cosine, 0.)
    width = cx.binary('mul_rows', ones.cols(0), span.rows(light, 1))
    soft = cx.binary('greater', width, zero)
    inverse = emit_recip_or(cx, width, soft, 0., seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    cx.release(width)
    cx.issue('mul', cosine, cosine, inverse)
    cx.release(inverse)
    lighting_diffuse._clamp(cx, cosine, 'max', 0.)
    lighting_diffuse._clamp(cx, cosine, 'min', 1.)
    smooth = cx.binary('scale', cosine, -2.)
    cx.issue('offset', smooth, smooth, 3.)
    cx.issue('mul', cosine, cosine, cosine)
    cx.issue('mul', smooth, smooth, cosine)
    cx.issue('copy_if', hard, smooth, soft)
    angular = fields['angular'].cols(light)
    cx.issue('fill', angular, angular, 0.)
    cx.issue('copy_if', angular, hard, enabled)
    for tile in (enabled, cosine, hard, soft, smooth):
        cx.release(tile)
    return angular


def emit(cx, model):
    fields = cx.fields
    shadow_filter.emit(cx, model)
    rgb = fields['rgb']
    cx.issue('fill', rgb, rgb, 0.)
    zero = cx.binary('fill', rgb.cols(0), 0.)
    ones = cx.binary('fill', rgb, 1.)
    edge = _limit(cx, fields['outer_angle'])
    span = _limit(cx, fields['inner_angle'])
    cx.issue('sub', span, span, edge)
    original = fields['normal']
    normal, normal_ok = material_lighting._unit(cx, original, zero)
    cx.release(normal_ok)
    fields['normal'] = normal
    eye, eye_ok = material_lighting._unit(cx, fields['view'], zero)
    power = cx.binary('scale', fields['mat_shininess'], 128.)
    for light in range(model.lights):
        delta = cx.binary('mul_rows', ones, fields['light_xpos'].rows(light, 1))
        cx.issue('sub', delta, delta, fields['pnt'])
        toward, distance_ok = material_lighting._unit(cx, delta, zero)
        cx.release(delta)
        angular = _cone(cx, light, toward, distance_ok, ones, zero, edge, span)
        cx.release(distance_ok)
        weight = cx.binary('mul', angular, fields['visibility'].cols(light))
        lambert = emit_dot3(cx, normal, toward)
        lighting_diffuse._clamp(cx, lambert, 'max', 0.)
        lighting_diffuse._clamp(cx, lambert, 'min', 1.)
        shine = material_lighting._highlight(cx, eye, eye_ok, toward, lambert, power, zero)
        cx.release(toward)
        active = cx.binary('greater', weight, zero)
        front = cx.binary('greater', lambert, zero)
        cx.issue('mul', active, active, front)
        cx.release(front)
        direct = cx.binary('mul_rows', fields['base_rgb'], fields['light_diffuse'].rows(light, 1))
        output = fields['per_light'].cols(3 * light, 3)
        cx.issue('fill', output, output, 0.)
        for channel in range(3):
            color = direct.cols(channel)
            cx.issue('mul', color, color, lambert)
            spec = cx.binary('mul_rows', shine, fields['light_specular'].rows(light, 1).cols(channel))
            cx.issue('add', color, color, spec)
            cx.release(spec)
            cx.issue('mul', color, color, weight)
            cx.issue('copy_if', output.cols(channel), color, active)
        cx.issue('add', rgb, rgb, output)
        for tile in (direct, weight, lambert, shine, active):
            cx.release(tile)
    fields['normal'] = original
    for tile in (zero, ones, edge, span, normal, eye, eye_ok, power):
        cx.release(tile)


def build(model, G=1, *, taps=False):
    """The kernel for ``model``; with ``taps`` the taps form (``shadow_filter._Taps``): no map in on-chip memory."""
    if min(model) < 1:
        raise ValueError('physical tiles require nonempty dimensions')
    samples, lights, height, width = model
    cx = _conv.Context(G)
    sizes = ((samples, 3),) * 3 + ((samples, 1), (samples, 3), (samples, 1), (samples, 1))
    sizes += ((lights, 3),) * 4 + ((lights, 1),) * 2
    sizes += ((lights, 16), (lights, 1 if taps else height * width), (lights, 1), (lights, 1))
    sizes += ((samples, lights),) * 3 + ((samples, lights * 8), (samples, lights * 4), (samples, lights * 3),
                                       (samples, 3))
    for name, size in zip(BINDING.reads + BINDING.writes, sizes, strict=True):
        dtype = nl.int32 if name in ('projected', 'texel_rc', 'passed') else nl.float32
        cx.fields[name] = cx.temp(*size, dtype)
    cx.instructions['DMA'] = len(sizes)
    fetch = shadow_filter._Taps(cx, {'depth': height * width}) if taps else None
    emit(cx, model)
    ports = shadow_filter._Ports(BINDING, cx, fetch)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    targets, results = ports.targets, ports.results

    @nki.jit
    def kernel(pnt, normal, view, valid, base_rgb, mat_specular, mat_shininess, light_xpos, light_xdir,
               light_diffuse, light_specular, inner_angle, outer_angle, light_matrix, depth, bias, light_valid):
        inputs = (pnt, normal, view, valid, base_rgb, mat_specular, mat_shininess, light_xpos, light_xdir,
                  light_diffuse, light_specular, inner_angle, outer_angle, light_matrix, depth, bias, light_valid)
        slots = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, source in zip(targets, inputs, strict=True):
            nisa.dma_copy(dst=slots[index], src=source)
        for instruction in ops:
            if instruction[0] in ('power', 'min', 'max'):
                lighting_diffuse._execute(slots, (instruction,))
            else:
                shadow_filter._execute(slots, (instruction,))
        outputs = [nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm) for index in results]
        for target, index in zip(outputs, results, strict=True):
            nisa.dma_copy(dst=target, src=slots[index])
        return tuple(outputs)

    return ports.kernel(_conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                                     cx.slot_bytes, kernel, shapes[:count]))


def spotlight_shading(*args, **kwargs):
    model, data = bind(*args, **kwargs)
    if data.angular.size:
        data = build(model).simulate(data)
    shadow = shadow_filter.ShadowFilter(*(getattr(data, name) for name in shadow_filter.BINDING.writes))
    return SpotlightShading(data.angular, shadow, data.per_light, data.rgb)
