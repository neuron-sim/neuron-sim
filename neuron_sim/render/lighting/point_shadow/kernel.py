"""Point-light cube shadow lookup on resident NKI tiles."""

from math import prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.ray_extra import kernel as _ray_extra
from neuron_sim.primitives import prim_recip
from neuron_sim.render.texture.texture_sample import kernel as texture_sample
from neuron_sim.render.lighting.shadow_filter import kernel as shadow_filter
from neuron_sim.types import Binding, make_data_class


class PointShadow(NamedTuple):
    face: np.ndarray
    uv: np.ndarray
    compare_depth: np.ndarray
    projected: np.ndarray
    texel_face: np.ndarray
    texel_rc: np.ndarray
    passed: np.ndarray
    visibility: np.ndarray


class ShadowSpec(NamedTuple):
    samples: int
    lights: int
    size: int


BINDING = Binding('point_shadow', ('pnt', 'light_xpos', 'light_xmat', 'depth', 'near', 'far', 'bias',
                                   'valid', 'light_valid'), PointShadow._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)
_OUTPUTS = (((), np.int32), ((2,), np.float32), ((), np.float32), ((), bool), ((4,), np.int32),
            ((4, 2), np.int32), ((4,), bool), ((), np.float32))


def bind(pnt, light_xpos, light_xmat, depth, near, far, bias, valid, *, light_valid=True):
    light_valid = np.asarray(light_valid)
    if pnt.dtype != np.float32 or valid.dtype != bool or light_valid.dtype != bool:
        raise TypeError('expected float32 points and boolean masks')
    if not valid.ndim or pnt.shape != (*valid.shape, 3):
        raise ValueError('expected pnt (E,...,3) and valid (E,...)')
    if depth.ndim not in (4, 5) or depth.shape[-3] != 6 or depth.shape[-2] != depth.shape[-1] or not depth.shape[-1]:
        raise ValueError('expected six nonempty square maps per light')
    envs, lights, size = len(valid), depth.shape[-4], depth.shape[-1]
    if light_xpos.ndim not in (2, 3) or light_xpos.shape[-2:] != (lights, 3):
        raise ValueError('expected one position per light')
    if light_xmat.ndim not in (3, 4) or light_xmat.shape[-3:] != (lights, 3, 3):
        raise ValueError('expected one rotation per light')
    shape = (*valid.shape, lights)

    def expand(field, *tail, dtype=np.float32):
        array = np.broadcast_to(np.asarray(field, dtype), (envs, lights, *tail))
        return np.broadcast_to(array.reshape(envs, *((1,) * (valid.ndim - 1)), lights, *tail), (*shape, *tail))

    inputs = (np.broadcast_to(pnt[..., None, :], (*shape, 3)), expand(light_xpos, 3), expand(light_xmat, 3, 3),
              np.broadcast_to(np.asarray(depth, np.float32), (envs, lights, 6, size, size)),
              expand(near), expand(far), expand(bias),
              np.broadcast_to(valid[..., None], shape), expand(light_valid, dtype=bool))
    outputs = [np.empty((*shape, *tail), dtype) for tail, dtype in _OUTPUTS]
    return ShadowSpec(prod(valid.shape[1:]), lights, size), _Data(envs, np.float32, *inputs, *outputs)


class _Work(_ray_extra._Math):
    def retain(self, *values):
        self.finish(*values)
        self.temps.extend(values)

    def inverse(self, value):
        return self.keep(prim_recip.emit_recip(self.cx, value, seed=lambda cx, tile: cx.binary('recip_exact', tile),
                                               steps=0))

    def finite(self, value):
        result = self.keep(self.cx.temp(*value.shape))
        self.cx.ops.append(('finite', result.ref(), value.ref(), None))
        self.cx.instructions['Scalar'] += 1
        return result

    def floor(self, value):
        rounded = self.keep(self.cx.temp(*value.shape, nl.int32))
        self.cx.issue('copy', rounded, value)
        return self.op('sub', rounded, self.op('greater', rounded, value))

    def taps(self, value):
        result = self.keep(self.cx.temp(value.shape[0], 4))
        for tap in range(4):
            self.cx.issue('copy', result.cols(tap), value)
        return result

    def complement(self, value):
        return self.op('sub', self.const(value, 1), value)

    def address(self, ray, *, taps=False):
        projection = _Work(self.cx)
        face, uv, major, basis = projection._project(ray, taps)
        outputs = (face, *uv, major, *basis)
        projection.finish(*outputs)
        self.temps.extend(outputs)
        return face, uv, major, basis

    def _project(self, ray, taps):
        op, select = self.op, self.select
        horizontal, vertical, forward = ray
        ax, ay, az = (op('abs', component) for component in ray)
        first = self.alu('gte', ax, self.alu('max', ay, az))
        second = self.alu('gte', ay, az)
        axis = select(first, horizontal, select(second, vertical, forward))
        major = op('abs', axis)
        negative = op('lt', axis, 0.)
        sign = op('offset', op('scale', negative, -2.), 1.)
        base = select(first, self.const(axis, 0), select(second, self.const(axis, 2), 4.))
        face = op('add', base, negative)
        right = select(first, op('mul', sign, op('neg', forward)), select(second, horizontal,
                                                                          op('mul', sign, horizontal)))
        down = select(first, op('neg', vertical), select(second, op('mul', sign, forward), op('neg', vertical)))
        basis = () if taps else (first, second, sign)
        self.retain(face, major, right, down, *basis)
        inverse = self.inverse(select(op('le', major, 0.), self.const(major, 1), major))

        def coordinate(plane):
            ratio = op('mul', plane, inverse)
            edge = op('offset', op('scale', op('lt', plane, 0.), -2.), 1.)
            ratio = select(self.alu('gte', op('abs', plane), major), edge, ratio)
            return op('scale', op('offset', ratio, 1.), .5)

        uv = tuple(map(coordinate, (right, down)))
        return face, uv, major, basis


def _footprint(work, uv, basis, size):
    op, select = work.op, work.select
    centers, fractions = [], []
    for coord, offsets in zip(uv, ((0, 2, 0, 2), (0, 0, 2, 2)), strict=True):
        pixel = op('offset', op('scale', coord, size), -.5)
        origin = work.floor(pixel)
        fractions.append(op('sub', pixel, origin))
        center = work.keep(work.cx.temp(pixel.shape[0], 4))
        doubled = op('scale', origin, 2.)
        for tap, offset in enumerate(offsets):
            work.cx.issue('offset', center.cols(tap), doubled, 1. + offset - size)
        centers.append(center)
    right, down = centers
    first, second, sign = map(work.taps, basis)
    normal = op('scale', sign, size)
    signed = op('mul', sign, right)
    ray = (select(first, normal, select(second, right, signed)),
           select(first, op('neg', down), select(second, normal, op('neg', down))),
           select(first, op('neg', signed), select(second, op('mul', sign, down), normal)))
    faces, coords, _, _ = work.address(ray, taps=True)
    limit = work.const(faces, size - 1)
    rows, cols = (work.alu('min', limit, work.floor(op('scale', coord, size))) for coord in reversed(coords))
    return faces, rows, cols, fractions


def _gather(work, model, faces, rows, cols):
    cx, op = work.cx, work.op
    offset = work.keep(cx.temp(*faces.shape))
    cx.ops.append(('light_offset', offset.ref(), model.samples, model.lights))
    cx.instructions['GpSimd'] += 1
    plane = op('add', faces, offset)
    line = op('add', op('scale', plane, float(model.size)), rows)
    indices = work.keep(cx.temp(*faces.shape, nl.uint32))
    cx.issue('add', indices, op('scale', line, float(model.size)), cols)
    stored = work.keep(cx.temp(*faces.shape))
    cx.ops.append(('lookup', stored.ref(), cx.fields['depth'].ref(), indices.ref()))
    cx.instructions['GpSimd'] += cx.G
    return stored


def emit(cx, model):
    fields = cx.fields
    work = _Work(cx)
    op, select = work.op, work.select
    delta = op('sub', fields['pnt'], fields['light_xpos'])
    local = work.keep(_math.emit_mat_t_vec(cx, fields['light_xmat'], delta))
    finite = work.keep(cx.temp(local.shape[0], 1))
    cx.issue('min_cols', finite, work.finite(local))
    face, uv, major, basis = work.address(tuple(select(finite, local.cols(axis), 0.) for axis in range(3)))
    near, far, bias = (fields[name] for name in ('near', 'far', 'bias'))
    projected = work.all(finite, fields['valid'], fields['light_valid'], work.finite(far), work.finite(bias),
                         op('greater', near, work.const(near, 0)), op('greater', far, near),
                         work.alu('gte', major, near), work.alu('gte', far, major))
    receiver = select(projected, op('sub', major, bias), 0.)
    cx.issue('copy', fields['projected'], projected)
    cx.issue('copy', fields['compare_depth'], receiver)
    cx.issue('copy', fields['face'], select(projected, face, -1.))
    for axis, coord in enumerate(uv):
        cx.issue('copy', fields['uv'].cols(axis), select(projected, coord, 0.))
    work.retain(projected, receiver, *basis)

    safe_uv = (fields['uv'].cols(0), fields['uv'].cols(1))
    faces, rows, cols, fractions = _footprint(work, safe_uv, basis, float(model.size))
    work.retain(projected, receiver, faces, rows, cols, *fractions)
    enabled = work.taps(projected)
    cx.issue('copy', fields['texel_face'], select(enabled, faces, -1.))
    for axis, coord in enumerate((rows, cols)):
        masked = select(enabled, coord, -1.)
        for tap in range(4):
            cx.issue('copy', fields['texel_rc'].cols(2 * tap + axis), masked.cols(tap))
    stored = _gather(work, model, faces, rows, cols)
    work.retain(projected, receiver, enabled, stored, *fractions)

    usable = work.all(enabled, work.finite(stored), op('ge', stored, 0.), op('le', stored, 1.))
    sample = select(usable, stored, 0.)
    front, back = (select(projected, plane, 1.) for plane in (near, far))
    ratio = op('mul', front, work.inverse(back))
    denominator = op('add', work.complement(sample), op('mul', sample, work.taps(ratio)))
    recovered = op('mul', work.taps(front), work.inverse(denominator))
    surface = select(op('ge', sample, 1.), work.taps(back), recovered)
    passed = work.all(usable, work.alu('gte', surface, work.taps(receiver)))
    cx.issue('copy', fields['passed'], passed)

    def blend(left, right, weight):
        return op('add', op('mul', work.complement(weight), left), op('mul', weight, right))

    across, down = fractions
    upper, lower = (blend(passed.cols(start), passed.cols(start + 1), across) for start in (0, 2))
    cx.issue('copy', fields['visibility'], blend(upper, lower, down))
    work.finish()


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'light_offset':
            dst = _conv._view(slots, dest)
            nisa.iota(dst=dst, pattern=[[0, dst.shape[1]], [0, left], [6, right], [0, 4]])
        elif kind in ('min', 'max', 'gte'):
            _ray_extra.execute_ops(slots, (instruction,))
        else:
            texture_sample._execute(slots, (instruction,))


def build(m, G=1, *, taps=False):
    """The kernel for ``m``; with ``taps`` the taps form (``shadow_filter._Taps``): no map in on-chip memory."""
    cx = _conv.Context(G)
    count = m.samples * m.lights
    if min(count, m.size) < 1:
        raise ValueError('physical batch needs nonempty points, lights and maps')
    texels = 6 * m.lights * m.size**2
    for name, width in zip(BINDING.reads, (3, 3, 9, 1 if taps else texels, 1, 1, 1, 1, 1), strict=True):
        dtype = nl.int32 if name in ('valid', 'light_valid') else nl.float32
        cx.fields[name] = cx.temp(1 if name == 'depth' else count, width, dtype)
    for name, (tail, dtype) in zip(BINDING.writes, _OUTPUTS, strict=True):
        cx.fields[name] = cx.temp(count, prod(tail), nl.float32 if dtype == np.float32 else nl.int32)
    fetch = shadow_filter._Taps(cx, {'depth': texels}) if taps else None
    emit(cx, m)
    cx.instructions['DMA'] = len(cx.fields)
    ports = shadow_filter._Ports(BINDING, cx, fetch)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets, results = ports.targets, ports.results

    @nki.jit
    def kernel(pnt, light_xpos, light_xmat, depth, near, far, bias, valid, light_valid):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (pnt, light_xpos, light_xmat, depth, near, far, bias, valid, light_valid)
        for index, source in zip(targets, inputs, strict=True):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        outputs = [nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm) for index in results]
        for target, index in zip(outputs, results, strict=True):
            nisa.dma_copy(dst=target, src=slots[index])
        return tuple(outputs)

    return ports.kernel(_conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                                     kernel, shapes[:9], (np.float32,) * 7 + (np.int32,) * 2))


def point_shadow(pnt, light_xpos, light_xmat, depth, near, far, bias, valid, *, light_valid=True):
    model, data = bind(pnt, light_xpos, light_xmat, depth, near, far, bias, valid, light_valid=light_valid)
    if data.face.size:
        data = build(model).simulate(data)
    return PointShadow(*(getattr(data, name) for name in BINDING.writes))
