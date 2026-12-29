"""Stable directional cascades from runtime perspective camera tiles."""

from math import pi
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.ray_prim import kernel as _ray_prim
from neuron_sim.primitives import prim_recip, prim_rsqrt, prim_trig
from neuron_sim.render.lighting.shadow_camera_union import kernel as union
from neuron_sim.render.lighting.shadow_receiver.kernel import _Work
from neuron_sim.types import Binding, Model, Option, make_data_class

BINDING = Binding('shadow_stable_cascades',
                  ('cam_xpos', 'cam_xmat', 'cam_fovy', 'aspect', 'light_xdir', 'splits', 'resolution', 'enabled'),
                  ('corners', 'bounds', 'aligned_bounds', 'texel_size', 'light_matrix', 'sample_matrix',
                   'level', 'valid'))
_Data = make_data_class(BINDING.reads + BINDING.writes)
_EPS = 2.**-23


class StableCascades(NamedTuple):
    corners: np.ndarray
    bounds: np.ndarray
    aligned_bounds: np.ndarray
    texel_size: np.ndarray
    light_matrix: np.ndarray
    sample_matrix: np.ndarray
    level: np.ndarray
    valid: np.ndarray


def bind(cam_xpos, cam_xmat, cam_fovy, aspect, light_xdir, splits, resolution, enabled=True):
    """Disabled or malformed intervals have zero geometry, level -1 and valid=False."""
    position = np.asarray(cam_xpos)
    rotation = np.asarray(cam_xmat, np.float32)
    if position.dtype != np.float32:
        raise TypeError('expected float32 camera positions')
    if position.ndim != 3 or position.shape[-1] != 3 or rotation.shape != (*position.shape, 3):
        raise ValueError('expected (E,C,3) positions and (E,C,3,3) rotations')
    envs, cameras = position.shape[:2]
    direction = np.broadcast_to(np.asarray(light_xdir, np.float32), (envs, 3))
    if not np.isfinite(position).all() or not np.isfinite(rotation).all():
        raise ValueError('expected finite camera poses')
    if np.shape(light_xdir)[-1:] != (3,) or not np.isfinite(direction).all() or not direction.any(axis=1).all():
        raise ValueError('expected finite nonzero light directions')
    fovy, ratio = (np.broadcast_to(np.asarray(value, np.float32), (cameras,)) for value in (cam_fovy, aspect))
    if not ((fovy > 0) & (fovy < 180) & np.isfinite(ratio) & (ratio > 0)).all():
        raise ValueError('expected vertical degrees in (0,180) and positive finite aspect')
    planes = np.asarray(splits, np.float32)
    if planes.ndim not in (1, 2) or planes.shape[-1] < 2:
        raise ValueError('expected near and far distances')
    levels = planes.shape[-1] - 1
    shape = (envs, cameras, levels)
    size, enabled = np.asarray(resolution), np.asarray(enabled)
    if size.dtype.kind not in 'iu' or size.shape[-1:] != (2,) or enabled.dtype != np.bool_:
        raise TypeError('expected integer (height,width) and boolean enabled')
    planes = np.broadcast_to(planes, (cameras, levels + 1))
    outputs = [np.empty((*shape, *tail), np.float32) for tail in ((8, 3), (2, 3), (2, 3), (2,), (4, 4), (4, 4))]
    data = _Data(envs, np.float32, position, rotation, np.broadcast_to(fovy, shape[:2]),
                 np.broadcast_to(ratio, shape[:2]), direction, np.broadcast_to(planes, (envs, *planes.shape)),
                 np.broadcast_to(size.astype(np.float32), (*shape, 2)), np.broadcast_to(enabled, shape),
                 *outputs, np.empty(shape, np.int32), np.empty(shape, bool))
    return _model(cameras, levels), data


def _inverse(work, value):
    return work.keep(prim_recip.emit_recip(work.cx, value, seed=_ray_prim._exact_seed, steps=0))


def _face(cx, face, position, rotation, horizontal, vertical, distance):
    work = _Work(cx)
    op = work.op
    for axis in range(3):
        along = [op('mul', rotation.cols(3 * axis + col), extent)
                 for col, extent in enumerate((horizontal, vertical, distance))]
        plus, minus = op('add', along[0], along[1]), op('sub', along[0], along[1])
        for corner, offset in enumerate((op('neg', minus), plus, minus, op('neg', plus))):
            target = cx.fields['corners'].cols(12 * face + 3 * corner + axis)
            cx.issue('add', target, position.cols(axis), op('sub', offset, along[2]))
        work.finish()


def _frusta(cx, model):
    work = _Work(cx)
    op, fields = work.op, cx.fields
    count = model.cameras * model.levels

    def expand(value):
        result = work.keep(cx.temp(count, value.shape[1]))
        for camera in range(model.cameras):
            work.custom('expand', result.rows(camera * model.levels, model.levels), value.rows(camera, 1))
        return result

    angle = op('scale', fields['cam_fovy'], pi / 360)
    sine, cosine = map(work.keep, prim_trig.emit_sincos(cx, angle))
    tangent = op('mul', sine, _inverse(work, cosine))
    width = expand(op('mul', tangent, fields['aspect']))
    height = expand(tangent)
    position, rotation = expand(fields['cam_xpos']), expand(fields['cam_xmat'])
    near, far = [work.keep(cx.temp(count, 1)) for _ in range(2)]
    for camera in range(model.cameras):
        for level in range(model.levels):
            index = camera * model.levels + level
            for offset, plane in enumerate((near, far)):
                cx.issue('copy', plane.rows(index, 1), fields['splits'].rows(camera, 1).cols(level + offset))
            target = fields['level'].rows(index, 1)
            cx.issue('fill', target, target, level)
    mask = op('mul', op('greater', far, near), op('greater', near, op('fill', near, 0.)))
    for check in (work.finite(far), work.all_cols(op('ge', fields['resolution'], 2.)), fields['enabled']):
        cx.issue('mul', mask, mask, check)
    cx.issue('copy', fields['valid'], mask)
    missing = work.keep(cx.temp(count, 1, nl.int32))
    cx.issue('fill', missing, missing, -1)
    cx.issue('copy_if', fields['level'], missing, op('le', mask, 0.))
    near, far = work.select(mask, near, 1.), work.select(mask, far, 2.)
    middle = op('scale', op('add', near, far), -.5)
    center = [op('add', position.cols(axis), op('mul', middle, rotation.cols(3 * axis + 2))) for axis in range(3)]
    for face, distance in enumerate((near, far)):
        horizontal, vertical = op('mul', width, distance), op('mul', height, distance)
        _face(cx, face, position, rotation, horizontal, vertical, distance)
    delta = (horizontal, vertical, op('add', far, middle))
    squared = work.dot(delta, delta)
    inverse = work.keep(prim_rsqrt.emit_rsqrt(cx, squared, seed=_ray_prim._exact_rsqrt_seed, steps=0))
    diameter = op('scale', op('mul', squared, inverse), 2 + 8 * _EPS)
    work.finish(*center, diameter, mask)
    return center, diameter, mask


def _bounds(cx, basis):
    work = _Work(cx)
    fields, op = cx.fields, work.op
    count = fields['bounds'].shape[0]
    points = work.custom('unpack', cx.temp(8 * count, 3), fields['corners'])
    for axis, vector in enumerate(basis):
        products = op('mul_rows', points, vector)
        projected = op('add', op('add', products.cols(0), products.cols(1)), products.cols(2))
        work.custom('reduce_min', fields['bounds'].cols(axis), projected)
        work.custom('reduce_max', fields['bounds'].cols(axis + 3), projected)
        work.finish()
    cx.issue('abs', points, points)
    norm = op('add', op('add', points.cols(0), points.cols(1)), points.cols(2))
    guard = work.custom('reduce_max', cx.temp(count, 1), norm)
    cx.issue('scale', guard, guard, 8 * _EPS)
    cx.release(points)
    work.finish()
    return guard


def _snap(work, axis, center, vector, diameter, mask):
    cx, op = work.cx, work.op
    size = work.select(mask, cx.fields['resolution'].cols(1 - axis), 2.)
    pitch = op('mul', diameter, _inverse(work, op('offset', size, -1.)))
    cx.issue('copy', cx.fields['texel_size'].cols(axis), pitch)
    terms = [op('mul_rows', component, vector.cols(col)) for col, component in enumerate(center)]
    coordinate = op('add', op('add', terms[0], terms[1]), terms[2])
    shifted = op('offset', op('mul', coordinate, _inverse(work, pitch)), .5)
    integer = work.keep(cx.temp(*shifted.shape, nl.int32))
    cx.issue('copy', integer, shifted)
    cell = op('sub', integer, op('greater', integer, shifted))
    cell = work.select(op('lt', op('abs', shifted), 2.**23), cell, shifted)
    snapped = op('mul', cell, pitch)
    half = op('scale', op('mul', pitch, size), .5)
    return op('sub', snapped, half), op('add', snapped, half), snapped, _inverse(work, half)


def emit(cx, model):
    fields = cx.fields
    basis = union._basis(cx)
    center, diameter, mask = _frusta(cx, model)
    guard = _bounds(cx, basis)
    matrix, sample = fields['light_matrix'], fields['sample_matrix']
    cx.issue('fill', matrix, matrix, 0.)
    cx.issue('fill', matrix.cols(15), matrix.cols(15), 1.)
    for axis, vector in enumerate(basis):
        work = _Work(cx)
        op = work.op
        if axis < 2:
            low, high, origin, scale = _snap(work, axis, center, vector, diameter, mask)
        else:
            lower, upper = fields['bounds'].cols(2), fields['bounds'].cols(5)
            low, high = op('sub', lower, guard), op('add', upper, guard)
            origin = op('scale', op('add', lower, upper), .5)
            scale = op('scale', _inverse(work, op('sub', high, low)), 2.)
        cx.issue('copy', fields['aligned_bounds'].cols(axis), low)
        cx.issue('copy', fields['aligned_bounds'].cols(axis + 3), high)
        for col in range(3):
            cx.issue('mul_rows', matrix.cols(4 * axis + col), scale, vector.cols(col))
        cx.issue('mul', matrix.cols(4 * axis + 3), op('neg', origin), scale)
        row = sample.cols(4 * axis, 4)
        cx.issue('scale', row, matrix.cols(4 * axis, 4), -.5 if axis == 1 else .5)
        cx.issue('offset', row.cols(3), row.cols(3), .5)
        work.finish()
    cx.issue('copy', sample.cols(12, 4), matrix.cols(12, 4))
    _math._release(cx, *basis, *center, diameter, guard)
    invalid = cx.binary('le', mask, 0.)
    for name in BINDING.writes[:6]:
        target = fields[name]
        zeros = cx.binary('fill', target, 0.)
        _Work(cx).custom('clear_rows', target, zeros, invalid.ref())
        cx.release(zeros)
    _math._release(cx, invalid, mask)


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'unpack':
            dst = _conv._view(slots, dest)
            nisa.tensor_copy(dst=dst, src=slots[left[0]].reshape(dst.shape), engine=nisa.vector_engine)
        elif kind == 'clear_rows':
            dst = _conv._view(slots, dest)
            predicate = _conv._view(slots, right).view(nl.uint32).broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=_conv._view(slots, left), predicate=predicate)
        else:
            union._execute(slots, (instruction,))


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


def _build(model, groups):
    cameras, levels = model.cameras, model.levels
    if min(cameras, levels) < 1:
        raise ValueError('expected nonempty physical tiles')
    count = cameras * levels
    cx = _conv.Context(groups)
    sizes = ((cameras, 3), (cameras, 9), (cameras, 1), (cameras, 1), (1, 3), (cameras, levels + 1),
             (count, 2), (count, 1), *((count, width) for width in (24, 6, 6, 2, 16, 16, 1, 1)))
    for name, shape in zip(BINDING.reads + BINDING.writes, sizes, strict=True):
        dtype = nl.int32 if name in ('enabled', 'level', 'valid') else nl.float32
        cx.fields[name] = cx.temp(*shape, dtype)
    cx.instructions['DMA'] = len(sizes)
    emit(cx, model)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(cam_xpos, cam_xmat, cam_fovy, aspect, light_xdir, splits, resolution, enabled):
        inputs = (cam_xpos, cam_xmat, cam_fovy, aspect, light_xdir, splits, resolution, enabled)
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(8):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in range(8, 16)]
        for index in range(8):
            nisa.dma_copy(dst=outputs[index], src=slots[8 + index])
        return outputs[0], outputs[1], outputs[2], outputs[3], outputs[4], outputs[5], outputs[6], outputs[7]

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, groups, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:8], (np.float32,) * 7 + (np.int32,))


def run(*args, **kwargs):
    model, data = bind(*args, **kwargs)
    if data.corners.size:
        data = build(model).simulate(data)
    return StableCascades(*(getattr(data, name) for name in BINDING.writes))
