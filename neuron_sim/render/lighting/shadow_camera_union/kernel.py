"""Directional shadow camera union on resident environment tiles."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.ray_prim import kernel as _ray_prim
from neuron_sim.primitives import prim_rsqrt
from neuron_sim.render.lighting.shadow_filter import kernel as shadow_filter
from neuron_sim.render.lighting.shadow_receiver import kernel as shadow_receiver
from neuron_sim.types import Binding, Model, Option, make_data_class

BINDING = Binding('shadow_camera_union', ('corners', 'light_xdir', 'resolution', 'valid', 'clip_bounds'),
                  ('bounds', 'aligned_bounds', 'light_matrix', 'covered', 'active'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


class ShadowCameraUnion(NamedTuple):
    bounds: np.ndarray
    aligned_bounds: np.ndarray
    light_matrix: np.ndarray
    covered: np.ndarray
    active: np.ndarray


def bind(corners, light_xdir, resolution, valid=True, *, clip_bounds=None):
    corners, resolution, valid = map(np.asarray, (corners, resolution, valid))
    if corners.dtype != np.float32 or resolution.dtype.kind not in 'iu' or valid.dtype != np.bool_:
        raise TypeError('expected float32 corners, integer resolution and boolean valid')
    if corners.ndim != 5 or corners.shape[-2:] != (8, 3):
        raise ValueError('expected (E,C,K,8,3) world corners')
    if resolution.shape[-1:] != (2,) or any(value < 2 for value in resolution.flat):
        raise ValueError('expected (height,width) with both dimensions >= 2')
    envs, cameras, levels = corners.shape[:3]
    direction = np.broadcast_to(np.asarray(light_xdir, np.float32), (envs, 3))
    if not np.isfinite(direction).all() or any(not any(row) for row in direction):
        raise ValueError('expected finite nonzero light direction')
    if valid.ndim == 2:
        valid = valid[..., None]
    valid = np.broadcast_to(valid, corners.shape[:3])
    size = np.broadcast_to(resolution, (envs, levels, 2)).astype(np.float32)
    box = (envs, levels, 2, 3)
    if clip_bounds is None:
        clip_bounds = [[-np.inf], [np.inf]]
    limits = np.broadcast_to(np.asarray(clip_bounds, np.float32), box)
    data = _Data(envs, np.float32, corners, direction, size, valid, limits,
                 np.zeros(box, np.float32), np.zeros(box, np.float32), np.zeros((envs, levels, 4, 4), np.float32),
                 np.zeros_like(valid), np.zeros((envs, levels), bool))
    return _model(cameras, levels), data


def _basis(cx):
    work = shadow_receiver._Work(cx)

    def unit(vector):
        squared = work.keep(_math.emit_dot3(cx, vector, vector))
        factor = work.keep(prim_rsqrt.emit_rsqrt(cx, squared, seed=_ray_prim._exact_rsqrt_seed, steps=0))
        return work.keep(_math._scale(cx, factor, vector))

    forward = unit(cx.fields['light_xdir'])
    use_y = work.op('lt', work.op('abs', forward.cols(1)), .99)
    up = work.keep(cx.temp(1, 3))
    cx.issue('fill', up, up, 0.)
    cx.issue('copy', up.cols(1), use_y)
    cx.issue('sub', up.cols(2), work.op('fill', use_y, 1.), use_y)
    right = unit(work.keep(_math.emit_cross(cx, forward, up)))
    vertical = _math.emit_cross(cx, right, forward)
    work.finish(right, forward)
    return right, vertical, forward


def _corners(cx, basis, count):
    work = shadow_receiver._Work(cx)
    corners = cx.fields['corners']
    finite = work.finite(corners)
    points = work.select(finite, corners, 0.)
    mask = work.custom('reduce_min', cx.temp(count, 1), finite)
    cx.issue('mul', mask, mask, cx.fields['valid'])
    boxes = cx.temp(count, 6)
    for axis, vector in enumerate(basis):
        products = cx.binary('mul_rows', points, vector)
        local = cx.binary('add', products.cols(0), products.cols(1))
        cx.issue('add', local, local, products.cols(2))
        work.custom('reduce_min', boxes.cols(axis), local)
        work.custom('reduce_max', boxes.cols(axis + 3), local)
        _math._release(cx, products, local)
    work.finish()
    return boxes, mask


def _union(cx, model, boxes, mask):
    cameras, levels = model.cameras, model.levels
    fields = cx.fields
    bounds, limits = fields['bounds'], fields['clip_bounds']
    active = cx.temp(levels, 1)
    cx.issue('fill', active, active, 0.)
    cx.issue('fill', bounds, bounds, 0.)
    valid_limits = cx.temp(levels, 1)
    ordered = cx.binary('greater', limits.cols(3, 3), limits.cols(0, 3))
    cx.issue('min_cols', valid_limits, ordered)
    cx.release(ordered)
    for camera in range(cameras):
        work = shadow_receiver._Work(cx)
        start = camera * levels
        box = boxes.rows(start, levels)
        covered = mask.rows(start, levels)
        cx.issue('mul', covered, covered, valid_limits)
        low, high = box.cols(0, 3), box.cols(3, 3)
        for value, limit, kind in ((low, limits.cols(0, 3), 'maximum'), (high, limits.cols(3, 3), 'minimum')):
            work.custom(kind, value, value, limit.ref())
        cx.issue('mul', covered, covered, work.all_cols(work.op('greater', high, low)))
        cx.issue('copy', fields['covered'].rows(start, levels), covered)
        for offset, kind in ((0, 'minimum'), (3, 'maximum')):
            target, value = bounds.cols(offset, 3), box.cols(offset, 3)
            merged = work.custom(kind, work.keep(cx.temp(levels, 3)), target, value.ref())
            for axis in range(3):
                cx.issue('copy_if', value.cols(axis), merged.cols(axis), active)
                cx.issue('copy_if', target.cols(axis), value.cols(axis), covered)
        work.custom('maximum', active, active, covered.ref())
        work.finish()
    cx.issue('copy', fields['active'], active)
    cx.release(valid_limits)
    return active


def _project(cx, basis, active):
    work = shadow_receiver._Work(cx)
    op, fields = work.op, cx.fields
    bounds, aligned, matrix = (fields[name] for name in BINDING.writes[:3])
    cx.issue('fill', matrix, matrix, 0.)
    cx.issue('copy', matrix.cols(15), active)
    for axis, vector in enumerate(basis):
        low, high = bounds.cols(axis), bounds.cols(axis + 3)
        span = work.select(active, op('sub', high, low), 1.)
        center = op('scale', op('add', low, high), .5)
        if axis < 2:
            size = fields['resolution'].cols(1 - axis)
            pitch = work.divide(span, op('offset', size, -1.))
            shifted = op('offset', work.divide(center, pitch), .5)
            rounded = work.keep(cx.temp(*active.shape, nl.int32))
            cx.issue('copy', rounded, shifted)
            cell = op('sub', rounded, op('greater', rounded, shifted))
            cell = work.select(op('lt', op('abs', shifted), 2.**23), cell, shifted)
            center = op('mul', cell, pitch)
            span = op('mul', pitch, size)
            half = work.select(active, op('scale', span, .5), 0.)
            low, high = op('sub', center, half), op('add', center, half)
        cx.issue('copy', aligned.cols(axis), low)
        cx.issue('copy', aligned.cols(axis + 3), high)
        scale = work.divide(op('scale', active, 2.), span)
        for col in range(3):
            cx.issue('copy_if', matrix.cols(4 * axis + col), op('mul_rows', scale, vector.cols(col)), active)
        cx.issue('copy_if', matrix.cols(4 * axis + 3), op('mul', op('neg', center), scale), active)
        work.finish()


def emit(cx, model):
    basis = _basis(cx)
    boxes, mask = _corners(cx, basis, model.cameras * model.levels)
    active = _union(cx, model, boxes, mask)
    _math._release(cx, boxes, mask)
    _project(cx, basis, active)
    _math._release(cx, active, *basis)


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind in ('reduce_min', 'reduce_max'):
            dst = _conv._view(slots, dest)
            source = slots[left[0]]
            width = source.shape[2] * source.shape[3] // dst.shape[2]
            grouped = source.reshape((128, dst.shape[1], dst.shape[2], width))
            nisa.tensor_reduce(dst=dst, data=grouped, axis=(3,), op=nl.min if kind == 'reduce_min' else nl.max)
        elif kind in ('minimum', 'maximum'):
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.minimum if kind == 'minimum' else nl.maximum,
                               engine=nisa.vector_engine)
        else:
            shadow_filter._execute(slots, (instruction,))


_MODELS = {}


def _model(cameras, levels):
    """The static model of ``cameras`` x ``levels`` tiles, one object per shape: the kernel is kept on it, so a
    step does not build it again (2026-12-29 chip profile: 9 ms a step with the stable fit)."""
    key = cameras, levels
    if key not in _MODELS:
        _MODELS[key] = Model(Option(), dict(cameras=cameras, levels=levels), {}, {}, np.float32)
    return _MODELS[key]


def build(m: Model, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(m, G):
    if min(m.cameras, m.levels) < 1:
        raise ValueError('physical tiles require nonempty camera and level axes')
    cx = _conv.Context(G)
    count, levels = m.cameras * m.levels, m.levels
    sizes = ((8 * count, 3), (1, 3), (levels, 2), (count, 1), (levels, 6),
             (levels, 6), (levels, 6), (levels, 16), (count, 1), (levels, 1))
    for name, size in zip(BINDING.reads + BINDING.writes, sizes, strict=True):
        dtype = nl.int32 if name in ('valid', 'covered', 'active') else nl.float32
        cx.fields[name] = cx.temp(*size, dtype)
    cx.instructions['DMA'] = len(sizes)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(corners, light_xdir, resolution, valid, clip_bounds):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (corners, light_xdir, resolution, valid, clip_bounds)
        for index in range(5):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in range(5, 10)]
        for index in range(5):
            nisa.dma_copy(dst=outputs[index], src=slots[index + 5])
        return outputs[0], outputs[1], outputs[2], outputs[3], outputs[4]

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:5], (np.float32, np.float32, np.float32, np.int32, np.float32))


def run(*args, **kwargs):
    spec, data = bind(*args, **kwargs)
    if data.corners.size:
        data = build(spec).simulate(data)
    return ShadowCameraUnion(*(getattr(data, name) for name in BINDING.writes))
