"""Runtime receiver planes and four-tap shadow comparison on trn2."""

from math import prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.ray_prim import kernel as _ray_prim
from neuron_sim.primitives import prim_recip, prim_rsqrt
from neuron_sim.render.lighting.shadow_filter import kernel as shadow_filter
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('shadow_receiver',
                  ('pnt', 'normal', 'light_matrix', 'depth', 'normal_offset', 'base_bias',
                   'slope_scale', 'max_bias', 'valid', 'matrix_valid', 'light_valid'),
                  ('receiver_depth', 'bias', 'visibility', 'projected'))
_Data = make_data_class(BINDING.reads + BINDING.writes)
ReceiverSpec = shadow_filter.FilterSpec


class ShadowReceiver(NamedTuple):
    receiver_depth: np.ndarray
    bias: np.ndarray
    visibility: np.ndarray
    projected: np.ndarray


def bind(pnt, normal, light_matrix, depth, valid, *, normal_offset=0, bias=0,
         slope_scale=0, max_bias=1, light_valid=True):
    light_valid = np.asarray(light_valid)
    if valid.ndim < 1 or pnt.shape != (*valid.shape, 3) or normal.shape != pnt.shape:
        raise ValueError('expected one world point and normal per surface')
    if pnt.dtype != np.float32 or valid.dtype != np.bool_ or light_valid.dtype != np.bool_:
        raise TypeError('expected float32 points and boolean masks')
    if depth.ndim not in (3, 4) or not min(depth.shape[-2:]):
        raise ValueError('expected nonempty depth maps')
    spec = ReceiverSpec(prod(valid.shape[1:]), *depth.shape[-3:])
    matrix_valid = True
    if getattr(light_matrix, '_fields', None) == ('matrix', 'inverse', 'valid'):
        matrix_valid = light_matrix.valid
        light_matrix = light_matrix.matrix
        if light_matrix.dtype != np.float32:
            raise TypeError('build projection in float32')
    matrix = np.asarray(light_matrix, np.float32)
    if matrix.ndim not in (3, 4) or matrix.shape[-3:] != (spec.lights, 4, 4):
        raise ValueError('expected one 4x4 matrix per map')
    lights = (len(valid), spec.lights)
    shape = (*valid.shape, spec.lights)
    params = [np.broadcast_to(np.asarray(value, np.float32), lights)
              for value in (normal_offset, bias, slope_scale, max_bias)]
    data = _Data(len(valid), np.float32, pnt, np.asarray(normal, np.float32),
                 np.broadcast_to(matrix, (*lights, 4, 4)),
                 np.broadcast_to(np.asarray(depth, np.float32), (*lights, spec.height, spec.width)),
                 *params, valid, np.broadcast_to(matrix_valid, lights), np.broadcast_to(light_valid, lights),
                 *(np.empty(shape, np.float32) for _ in range(3)), np.empty(shape, bool))
    return spec, data


class _Work(_ray_prim._Work):
    def custom(self, kind, dst, src, arg=None):
        self.cx.ops.append((kind, dst.ref(), src.ref(), arg))
        engine = {'finite': 'Scalar', 'gather': 'GpSimd'}.get(kind, 'Vector')
        self.cx.instructions[engine] += self.cx.G if kind == 'gather' else 1
        return dst

    def finite(self, value):
        return self.custom('finite', self.keep(self.cx.temp(*value.shape)), value)

    def all_cols(self, value):
        result = self.keep(self.cx.temp(value.shape[0], 1))
        self.cx.issue('min_cols', result, value)
        return result

    def maximum(self, first, second):
        return self.select(self.op('greater', first, second), first, second)

    def divide(self, numerator, denominator):
        return self.keep(prim_recip.emit_div(self.cx, numerator, denominator,
                                             seed=_ray_prim._exact_seed, steps=0))

    def ratios(self, values, denominator, mask):
        safe = self.select(mask, denominator, 1.)
        scale = self.select(self.op('lt', safe, 2.**-126), self.op('fill', mask, 2.**24), 1.)
        inverse = self.keep(prim_recip.emit_recip(self.cx, self.op('mul', safe, scale),
                                                  seed=_ray_prim._exact_seed, steps=0))
        return [self.op('mul', self.op('mul', self.select(mask, value, 0.), scale), inverse) for value in values]

    def transform(self, vector, matrix, axis, transpose=False):
        terms = [self.op('mul_rows', value, matrix.cols(4 * index + axis if transpose else 4 * axis + index))
                 for index, value in enumerate(vector)]
        if not transpose:
            terms.append(self.custom('expand', self.keep(self.cx.temp(*vector[0].shape)), matrix.cols(4 * axis + 3)))
        for term in terms[1:]:
            self.cx.issue('add', terms[0], terms[0], term)
        return terms[0]


def _calibrate(cx):
    """All lights in parallel; reuse the upper/lower row-pair minors."""
    work = _Work(cx)
    op = work.op
    source = cx.fields['light_matrix']
    finite = work.finite(source)
    matrix = work.select(finite, source, 0.)
    valid = work.all_cols(finite)
    for name in ('matrix_valid', 'light_valid'):
        cx.issue('mul', valid, valid, cx.fields[name])

    def entry(row, col):
        return matrix.cols(4 * row + col)

    minors = {}
    for start in (0, 2):
        for first in range(4):
            for last in range(first + 1, 4):
                minors[start, first, last] = op('sub', op('mul', entry(start, first), entry(start + 1, last)),
                                               op('mul', entry(start, last), entry(start + 1, first)))
    cofactors = work.keep(cx.temp(*matrix.shape))
    for row in range(4):
        pair = 2 if row < 2 else 0
        for col in range(4):
            first, middle, last = [index for index in range(4) if index != col]
            leading = op('mul', entry(row ^ 1, first), minors[pair, middle, last])
            center = op('mul', entry(row ^ 1, middle), minors[pair, first, last])
            trailing = op('mul', entry(row ^ 1, last), minors[pair, first, middle])
            total = op('add', op('sub', leading, center), trailing)
            cx.issue('neg' if (row + col) % 2 else 'copy', cofactors.cols(4 * col + row), total)
    det = work.dot([entry(0, col) for col in range(4)], [cofactors.cols(4 * col) for col in range(4)])
    cx.issue('mul', valid, valid, work.finite(det))
    cx.issue('mul', valid, valid, op('greater', op('abs', det), op('fill', det, 0.)))
    reciprocal = work.keep(prim_recip.emit_recip_or(cx, det, valid, 0., seed=_ray_prim._exact_seed, steps=0))
    inverse = work.keep(cx.temp(*matrix.shape))
    for col in range(16):
        cx.issue('mul', inverse.cols(col), cofactors.cols(col), reciprocal)
    cx.issue('mul', valid, valid, work.all_cols(work.finite(inverse)))
    work.finish(matrix, inverse, valid)
    return matrix, inverse, valid


def _normalize(cx):
    work = _Work(cx)
    normal = cx.fields['normal']
    components = [normal.cols(axis) for axis in range(3)]
    mask = work.op('copy', cx.fields['valid'])
    magnitude = work.op('fill', mask, 0.)
    for value in components:
        cx.issue('mul', mask, mask, work.finite(value))
        magnitude = work.maximum(magnitude, work.op('abs', value))
    cx.issue('mul', mask, mask, work.op('greater', magnitude, work.op('fill', mask, 0.)))
    scaled = work.ratios(components, magnitude, mask)
    norm2 = work.select(mask, work.dot(scaled, scaled), 1.)
    factor = work.keep(prim_rsqrt.emit_rsqrt(cx, norm2, seed=_ray_prim._exact_rsqrt_seed, steps=0))
    unit = [work.op('mul', value, factor) for value in scaled]
    work.finish(mask, *unit)
    return mask, unit


def _project(cx, model, light, active, unit, calibration):
    work = _Work(cx)
    op = work.op
    fields = cx.fields
    matrix, inverse, enabled = (tile.rows(light, 1) for tile in calibration)
    mask = op('mul_rows', active, enabled)
    params = []
    for name in ('normal_offset', 'base_bias', 'slope_scale', 'max_bias'):
        value = work.custom('expand', work.keep(cx.temp(model.samples, 1)), fields[name].rows(light, 1))
        cx.issue('mul', mask, mask, work.finite(value))
        cx.issue('mul', mask, mask, op('ge', value, 0.))
        params.append(value)
    offset, base, scale, limit = params
    offset = work.select(mask, offset, 0.)
    points = fields['pnt']
    cx.issue('mul', mask, mask, work.all_cols(work.finite(points)))
    shifted = [op('add', work.select(mask, points.cols(axis), 0.), op('mul', offset, value))
               for axis, value in enumerate(unit)]
    distance = op('neg', work.dot(shifted, unit))
    clip = [work.transform(shifted, matrix, axis) for axis in range(4)]
    plane = [work.transform((*unit, distance), inverse, axis, True) for axis in range(3)]
    for value in clip + plane:
        cx.issue('mul', mask, mask, work.finite(value))
    divisor = clip.pop()
    zero = op('fill', mask, 0.)
    cx.issue('mul', mask, mask, op('greater', divisor, zero))
    for value in clip:
        inside = op('abs', value)
        work.custom('lte', inside, inside, divisor.ref())
        cx.issue('mul', mask, mask, inside)
    coords = work.ratios(clip, divisor, mask)
    receiver = work.select(mask, op('scale', op('offset', coords[2], 1.), .5), 0.)
    horizontal, vertical, axial = [op('abs', value) for value in plane]
    rise = work.maximum(op('scale', horizontal, 1. / model.width), op('scale', vertical, 1. / model.height))
    regular = op('greater', axial, zero)
    slope = work.divide(op('mul', work.select(mask, scale, 0.), rise), work.select(regular, axial, 1.))
    extra = work.select(regular, slope, work.select(op('greater', scale, zero), limit, 0.))
    total = op('add', base, extra)
    applied = work.select(mask, work.select(op('greater', total, limit), limit, total), 0.)
    for name, value in (('receiver_depth', receiver), ('bias', applied), ('projected', mask)):
        cx.issue('copy', fields[name].cols(light), value)
    threshold = op('sub', receiver, applied)
    work.finish(mask, threshold, *coords[:2])
    return mask, threshold, *coords[:2]


def _sample(cx, model, light, mask, threshold, horizontal, vertical):
    work = _Work(cx)
    cx.issue('neg', vertical, vertical)
    top = work.keep(shadow_filter._axis(cx, vertical, model.height))
    left = work.keep(shadow_filter._axis(cx, horizontal, model.width))
    indices = work.keep(cx.temp(model.samples, 4, nl.uint32))
    for tap in range(4):
        row = work.op('offset', top, float(tap // 2))
        col = work.op('offset', left, float(tap % 2))
        work.custom('clamp', row, row, float(model.height - 1))
        work.custom('clamp', col, col, float(model.width - 1))
        cx.issue('scale', row, row, float(model.width))
        cx.issue('add', indices.cols(tap), row, col)
    depths = work.keep(cx.temp(model.samples, 4))
    work.custom('gather', depths, cx.fields['depth'].rows(light, 1), indices.ref())
    passed = work.op('mul', work.op('ge', depths, 0.), work.op('le', depths, 1.))
    for tap in range(4):
        value = depths.cols(tap)
        work.custom('lte', value, threshold, value.ref())
        cx.issue('mul', value, value, mask)
    cx.issue('mul', passed, passed, depths)
    rows = [work.keep(shadow_filter._mix(cx, passed.cols(start), passed.cols(start + 1), horizontal))
            for start in (0, 2)]
    visibility = work.keep(shadow_filter._mix(cx, *rows, vertical))
    cx.issue('copy', cx.fields['visibility'].cols(light), visibility)
    work.finish()


def emit(cx, model):
    calibration = _calibrate(cx)
    active, unit = _normalize(cx)
    for light in range(model.lights):
        projected = _project(cx, model, light, active, unit, calibration)
        _sample(cx, model, light, *projected)
        for tile in projected:
            cx.release(tile)
    for tile in (active, *unit, *calibration):
        cx.release(tile)


def build(m: ReceiverSpec, G=1, *, taps=False):
    """The kernel for ``m``; with ``taps`` the taps form (``shadow_filter._Taps``): no map in on-chip memory."""
    if min(m) < 1:
        raise ValueError('physical tiles require nonempty dimensions')
    cx = _conv.Context(G)
    samples, lights, height, width = m
    sizes = ((samples, 3), (samples, 3), (lights, 16), (lights, 1 if taps else height * width),
             *((lights, 1),) * 4, (samples, 1), (lights, 1), (lights, 1), *((samples, lights),) * 4)
    for index, (name, size) in enumerate(zip(BINDING.reads + BINDING.writes, sizes, strict=True)):
        cx.fields[name] = cx.temp(*size, nl.int32 if index in (8, 9, 10, 14) else nl.float32)
    cx.instructions['DMA'] = len(sizes)
    fetch = shadow_filter._Taps(cx, {'depth': height * width}) if taps else None
    emit(cx, m)
    ports = shadow_filter._Ports(BINDING, cx, fetch)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets, results = ports.targets, ports.results

    @nki.jit
    def kernel(pnt, normal, light_matrix, depth, normal_offset, base_bias, slope_scale,
               max_bias, valid, matrix_valid, light_valid):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (pnt, normal, light_matrix, depth, normal_offset, base_bias, slope_scale,
                  max_bias, valid, matrix_valid, light_valid)
        for index, source in zip(targets, inputs, strict=True):
            nisa.dma_copy(dst=slots[index], src=source)
        shadow_filter._execute(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in results]
        for target, index in zip(outputs, results, strict=True):
            nisa.dma_copy(dst=target, src=slots[index])
        return tuple(outputs)

    return ports.kernel(_conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                                     kernel, shapes[:11], (np.float32,) * 8 + (np.int32,) * 3))


def shadow_receiver(*args, **kwargs):
    spec, data = bind(*args, **kwargs)
    if data.projected.size:
        data = build(spec).simulate(data)
    return ShadowReceiver(*(getattr(data, name) for name in BINDING.writes))
