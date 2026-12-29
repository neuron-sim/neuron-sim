"""Runtime directional cascades, one camera per physical batch lane."""

from contextlib import contextmanager
from dataclasses import dataclass
from math import pi, prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.render.texture.texture_sample import kernel as texture_sample
from neuron_sim.render.lighting.shadow_filter import kernel as shadow_filter
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('cascade_shadow', ('pnt', 'valid', 'cam_xpos', 'cam_xmat', 'cam_fovy', 'aspect', 'light_xdir',
                                     'splits', 'depth', 'overlap', 'bias'),
                  ('corners', 'bounds', 'light_matrix', 'cascade', 'weight', 'visibility'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


class CascadeProjection(NamedTuple):
    corners: np.ndarray
    bounds: np.ndarray
    light_matrix: np.ndarray


class CascadeShadow(NamedTuple):
    projection: CascadeProjection
    cascade: np.ndarray
    weight: np.ndarray
    visibility: np.ndarray


@dataclass(frozen=True)
class CascadeSpec:
    samples: int
    levels: int
    height: int
    width: int


def bind(pnt, valid, cam_xpos, cam_xmat, cam_fovy, aspect, light_xdir, splits, depth, overlap=0, bias=0):
    if valid.ndim < 2 or pnt.shape != (*valid.shape, 3):
        raise ValueError('expected matching environment, camera and point axes')
    if pnt.dtype != np.float32 or valid.dtype != np.bool_:
        raise TypeError('expected float32 points and boolean validity')
    envs, cameras = valid.shape[:2]
    if cam_xpos.shape != (envs, cameras, 3) or cam_xmat.shape != (envs, cameras, 3, 3):
        raise ValueError('expected camera poses (E,C,3) and (E,C,3,3)')
    if depth.ndim != 5 or depth.shape[:2] != (envs, cameras) or min(depth.shape[2:]) < 1:
        raise ValueError('expected nonempty (E,C,K,H,W) maps')
    levels, height, width = depth.shape[2:]
    samples = prod(valid.shape[2:])
    batch = envs * cameras
    splits = np.asarray(splits, np.float32)
    if splits.ndim not in (1, 2) or splits.shape[-1] != levels + 1:
        raise ValueError('expected K+1 splits')
    splits = np.broadcast_to(splits, (cameras, levels + 1))
    overlap = np.asarray(overlap, np.float32)
    if overlap.ndim or not 0 <= overlap < np.inf:
        raise ValueError('invalid overlap')
    for edges in splits:
        if not 0 < edges[0] or not np.isfinite(edges[-1]) or not (edges[1:] > edges[:-1]).all():
            raise ValueError('expected finite positive increasing splits')
        if (edges[1:-1] - edges[:-2] < overlap).any():
            raise ValueError('overlap exceeds preceding split width')
    fovy = np.broadcast_to(np.asarray(cam_fovy, np.float32), (cameras,))
    aspect = np.broadcast_to(np.asarray(aspect, np.float32), (cameras,))
    if not ((fovy > 0) & (fovy < 180) & (aspect > 0) & np.isfinite(aspect)).all():
        raise ValueError('invalid cam_fovy or aspect')
    direction = np.broadcast_to(np.asarray(light_xdir, np.float32), (envs, 3))
    if not np.isfinite(direction).all() or (direction == 0).all(axis=1).any():
        raise ValueError('expected finite nonzero light direction')

    def pack(value, *tail):
        return np.broadcast_to(np.asarray(value, np.float32), (envs, cameras, *tail)).reshape(batch, *tail)

    inputs = (pnt.reshape(batch, samples, 3), valid.reshape(batch, samples), pack(cam_xpos, 3),
              pack(cam_xmat, 3, 3), pack(fovy), pack(aspect), pack(direction[:, None], 3),
              pack(splits, levels + 1), pack(depth, levels, height, width), pack(overlap), pack(bias, levels))
    outputs = (np.empty((batch, levels, 8, 3), np.float32), np.empty((batch, levels, 2, 3), np.float32),
               np.empty((batch, levels, 4, 4), np.float32), np.empty((batch, samples), np.int32),
               np.empty((batch, samples), np.float32), np.empty((batch, samples), np.float32))
    return CascadeSpec(samples, levels, height, width), _Data(batch, np.float32, *inputs, *outputs)


def unpack(data, shape):
    projection = CascadeProjection(*(getattr(data, name).reshape(*shape[:2], *getattr(data, name).shape[1:])
                                     for name in BINDING.writes[:3]))
    return CascadeShadow(projection, *(getattr(data, name).reshape(shape) for name in BINDING.writes[3:]))


@contextmanager
def _scratch(cx):
    borrowed = set(range(len(cx.shapes))) - cx.free
    yield
    for slot in set(range(len(cx.shapes))) - cx.free - borrowed:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def _custom(cx, kind, dst, src, arg=None):
    cx.ops.append((kind, dst.ref(), src.ref(), arg))
    engine = {'finite': 'Scalar', 'lookup': 'GpSimd'}.get(kind, 'Vector')
    cx.instructions[engine] += cx.G if kind == 'lookup' else 1
    return dst


def _repeat(cx, src, rows):
    return _custom(cx, 'repeat', cx.temp(rows, src.shape[1]), src, rows)


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'repeat':
            nisa.tensor_copy(dst=_conv._view(slots, dest), src=_conv._view(slots, left).broadcast(2, right),
                             engine=nisa.vector_engine)
        elif kind in ('min', 'max', 'le_pair'):
            func = nl.minimum if kind == 'min' else (nl.maximum if kind == 'max' else nl.less_equal)
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=func, engine=nisa.vector_engine)
        else:
            texture_sample._execute(slots, (instruction,))


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _projection(cx, levels):
    fields, op = cx.fields, cx.binary
    forward, _ = emit_normalize3(cx, fields['light_xdir'])
    use_y = op('lt', op('abs', forward.cols(1)), .99)
    up = _math._join(cx, op('fill', use_y, 0.), use_y, op('lt', use_y, .5))
    right, _ = emit_normalize3(cx, _math.emit_cross(cx, forward, up))
    basis = _repeat(cx, _math._join(cx, right, _math.emit_cross(cx, right, forward), forward), levels)
    half = op('scale', fields['cam_fovy'], pi / 360)
    cosine = op('sin', op('offset', op('neg', half), pi / 2))
    vertical = op('mul', op('sin', half), emit_recip(cx, cosine, seed=_exact, steps=0))
    horizontal = op('mul', vertical, fields['aspect'])
    rays = cx.temp(4, 3)
    for index, (side, top) in enumerate(((-1., 1.), (1., 1.), (1., -1.), (-1., -1.))):
        ray = rays.rows(index, 1)
        cx.issue('scale', ray.cols(0), horizontal, side)
        cx.issue('scale', ray.cols(1), vertical, top)
        cx.issue('fill', ray.cols(2), ray.cols(2), -1.)
    world = _math.emit_mat_vec(cx, _repeat(cx, fields['cam_xmat'], 4), rays)
    origin = _repeat(cx, fields['cam_xpos'], levels)
    edges = fields['splits']
    near = op('copy', edges.rows(0, levels))
    if levels > 1:
        tail = near.rows(1, levels - 1)
        cx.issue('sub', tail, tail, _repeat(cx, fields['overlap'], levels - 1))
    lower, upper = fields['bounds'].cols(0, 3), fields['bounds'].cols(3, 3)
    for index in range(8):
        with _scratch(cx):
            plane = near if index < 4 else edges.rows(1, levels)
            ray = _repeat(cx, world.rows(index % 4, 1), levels)
            corner = _math.emit_scale_add(cx, origin, plane, ray)
            cx.issue('copy', fields['corners'].cols(3 * index, 3), corner)
            local = _math.emit_mat_vec(cx, basis, corner)
            for target, kind in ((lower, 'min'), (upper, 'max')):
                if index == 0:
                    cx.issue('copy', target, local)
                else:
                    _custom(cx, kind, target, target, local.ref())
    matrix = fields['light_matrix']
    inverse = emit_recip(cx, op('sub', upper, lower), seed=_exact, steps=0)
    scale = op('scale', inverse, 2.)
    shift = op('mul', op('neg', op('add', upper, lower)), inverse)
    for axis in range(3):
        row = _math._scale(cx, scale.cols(axis), basis.cols(3 * axis, 3))
        cx.issue('copy', matrix.cols(4 * axis, 3), row)
        cx.issue('copy', matrix.cols(4 * axis + 3), shift.cols(axis))
    cx.issue('fill', matrix.cols(12, 3), matrix.cols(12, 3), 0.)
    cx.issue('fill', matrix.cols(15), matrix.cols(15), 1.)


def _axis(cx, coord, size):
    op = cx.binary
    pixel = op('offset', op('scale', op('offset', coord, 1.), size / 2), -.5)
    rounded = cx.temp(*pixel.shape, nl.int32)
    cx.issue('copy', rounded, pixel)
    base = op('sub', rounded, op('greater', rounded, pixel))
    taps = [_custom(cx, 'clamp', cx.temp(*base.shape), value, float(size - 1))
            for value in (base, op('offset', base, 1.))]
    return taps, op('sub', pixel, base)


def _lerp(cx, first, second, fraction):
    op = cx.binary
    return op('add', op('mul', op('offset', op('neg', fraction), 1.), first), op('mul', fraction, second))


def _le(cx, first, second):
    return _custom(cx, 'le_pair', cx.temp(*first.shape), first, second.ref())


def _filter(cx, spec, level):
    fields, op = cx.fields, cx.binary
    matrix = _repeat(cx, fields['light_matrix'].rows(level, 1), spec.samples)
    bias = _repeat(cx, fields['bias'].rows(level, 1), spec.samples)
    active = _custom(cx, 'finite', cx.temp(spec.samples, 1), bias)
    coords = []
    for axis in range(3):
        offset = 4 * axis
        dot = _math.emit_dot3(cx, fields['pnt'], matrix.cols(offset, 3))
        value = op('add', dot, matrix.cols(offset + 3))
        cx.issue('mul', active, active, op('le', op('abs', value), 1.))
        coords.append(value)
    col, row, depth = (cx.select(active, value, 0.) for value in coords)
    cols, dx = _axis(cx, col, spec.width)
    rows, dy = _axis(cx, op('neg', row), spec.height)
    receiver = op('sub', op('scale', op('offset', depth, 1.), .5), bias)
    lines = []
    for row in rows:
        start = op('offset', op('scale', row, float(spec.width)), float(level * spec.height * spec.width))
        taps = []
        for col in cols:
            address = cx.temp(spec.samples, 1, nl.uint32)
            cx.issue('add', address, start, col)
            stored = _custom(cx, 'lookup', cx.temp(spec.samples, 1), fields['depth'], address.ref())
            good = op('mul', op('ge', stored, 0.), op('le', stored, 1.))
            taps.append(op('mul', good, _le(cx, receiver, stored)))
        lines.append(_lerp(cx, *taps, dx))
    return cx.select(active, _lerp(cx, *lines, dy), 0.)


def emit(cx, spec):
    fields, op = cx.fields, cx.binary
    with _scratch(cx):
        _projection(cx, spec.levels)
    count = spec.samples
    with _scratch(cx):
        relative = op('sub', fields['pnt'], _repeat(cx, fields['cam_xpos'], count))
        rotation = fields['cam_xmat']
        axis = _math._join(cx, *(rotation.cols(index) for index in (2, 5, 8)))
        view = op('neg', _math.emit_dot3(cx, relative, _repeat(cx, axis, count)))
        overlap = _repeat(cx, fields['overlap'], count)
        positive = op('greater', overlap, op('fill', view, 0.))
        inverse = emit_recip_or(cx, overlap, positive, 0., seed=_exact, steps=0)
        lower = _repeat(cx, fields['splits'].rows(0, 1), count)
        weight, visibility = fields['weight'], fields['visibility']
        index = op('fill', view, -1.)
        cx.issue('fill', weight, weight, 0.)
        cx.issue('fill', visibility, visibility, 0.)
        previous = op('fill', view, 0.)
        for level in range(spec.levels):
            end = _repeat(cx, fields['splits'].rows(level + 1, 1), count)
            with _scratch(cx):
                last = level == spec.levels - 1
                before = _le(cx, view, end) if last else op('greater', end, view)
                selected = op('mul', op('mul', _le(cx, lower, view), before), op('copy', fields['valid']))
                sample = _filter(cx, spec, level)
                mixed = _lerp(cx, visibility, sample, weight)
                cx.issue('copy_if', visibility, mixed, previous)
                cx.issue('copy_if', visibility, sample, selected)
                cx.issue('copy_if', index, op('fill', view, float(level)), selected)
                if not last:
                    ramp = op('mul', op('sub', view, op('sub', end, overlap)), inverse)
                    _custom(cx, 'clamp', ramp, ramp, 1.)
                    cx.issue('copy_if', weight, ramp, selected)
                cx.issue('copy', previous, selected)
            cx.release(lower)
            lower = end
        cx.issue('copy', fields['cascade'], index)


def build(m: CascadeSpec, G=1, *, taps=False):
    """The kernel for ``m``; with ``taps`` the taps form (``shadow_filter._Taps``): no map in on-chip memory."""
    cx = _conv.Context(G)
    count, levels = m.samples, m.levels
    texels = levels * m.height * m.width
    sizes = ((count, 3), (count, 1), (1, 3), (1, 9), (1, 1), (1, 1), (1, 3), (levels + 1, 1),
             (1, 1 if taps else texels), (1, 1), (levels, 1), (levels, 24), (levels, 6),
             (levels, 16), (count, 1), (count, 1), (count, 1))
    for name, size in zip((*BINDING.reads, *BINDING.writes), sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name in ('valid', 'cascade') else nl.float32)
    fetch = shadow_filter._Taps(cx, {'depth': texels}) if taps else None
    emit(cx, m)
    cx.instructions['DMA'] = len(sizes)
    ports = shadow_filter._Ports(BINDING, cx, fetch)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets, results = ports.targets, ports.results

    @nki.jit
    def kernel(pnt, valid, cam_xpos, cam_xmat, cam_fovy, aspect, light_xdir, splits, depth, overlap, bias):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (pnt, valid, cam_xpos, cam_xmat, cam_fovy, aspect, light_xdir, splits, depth, overlap, bias)
        for index, source in zip(targets, inputs, strict=True):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in results]
        for target, index in zip(outputs, results, strict=True):
            nisa.dma_copy(dst=target, src=slots[index])
        return tuple(outputs)

    types = tuple(np.int32 if name == 'valid' else np.float32 for name in BINDING.reads)
    return ports.kernel(_conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                                     kernel, shapes[:len(types)], types))


def cascade_shadow(pnt, valid, cam_xpos, cam_xmat, cam_fovy, aspect, light_xdir, splits, depth, overlap=0, bias=0):
    spec, data = bind(pnt, valid, cam_xpos, cam_xmat, cam_fovy, aspect, light_xdir, splits, depth, overlap, bias)
    return unpack(build(spec).simulate(data), valid.shape)
