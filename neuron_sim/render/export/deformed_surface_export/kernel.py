"""Expand deformed nodes into a triangle list with smooth normals and split tangent frames."""

from dataclasses import dataclass, field
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _join, _release, _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class


class DeformedSurfaceExport(NamedTuple):
    position: np.ndarray
    normal: np.ndarray
    tangent: np.ndarray
    handedness: np.ndarray
    uv: np.ndarray
    node_id: np.ndarray
    face_valid: np.ndarray
    normal_valid: np.ndarray
    tangent_valid: np.ndarray


BINDING = Binding('deformed_surface_export', ('nodes',), DeformedSurfaceExport._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)
_EPS = float(np.finfo(np.float32).eps)


@dataclass(frozen=True, eq=False)
class Surface:
    vertices: int
    tri: np.ndarray
    smooth: np.ndarray
    chart: np.ndarray
    uv: np.ndarray
    _cache: dict = field(default_factory=dict)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


def _groups(*labels):
    keys = np.rec.fromarrays([label.ravel() for label in labels])
    return np.unique(keys, return_inverse=True)[1]


def bind(position, tri, smoothing_group, uv, seam):
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected position (E,V,3)')
    if position.dtype != np.float32 or uv.dtype != np.float32:
        raise TypeError('expected float32 position and uv')
    if tri.ndim != 2 or tri.shape[1] != 3 or seam.shape != tri.shape or uv.shape != (*tri.shape, 2):
        raise ValueError('expected tri and seam (T,3), uv (T,3,2)')
    if smoothing_group.shape == (len(tri),):
        smoothing_group = np.broadcast_to(smoothing_group[:, None], tri.shape)
    if smoothing_group.shape != tri.shape:
        raise ValueError('expected smoothing_group (T,) or (T,3)')
    if any(array.dtype.kind not in 'iu' for array in (tri, seam, smoothing_group)):
        raise TypeError('expected integer topology')
    if np.any(tri < 0) or np.any(tri >= position.shape[1]):
        raise ValueError('node index out of range')
    smooth = _groups(tri, smoothing_group)
    chart = _groups(smooth, seam, uv[..., 0], uv[..., 1])
    model = Surface(position.shape[1], tri.copy(), smooth, chart, uv.copy())
    for array in (model.tri, model.smooth, model.chart, model.uv):
        array.flags.writeable = False
    count = len(position)
    shape = (count, tri.size)
    data = _Data(count, np.float32, position, *(np.empty((*shape, 3), np.float32) for _ in range(3)),
                 np.empty(shape, np.float32), np.empty((*shape, 2), np.float32), np.empty(shape, tri.dtype),
                 np.empty((count, len(tri)), bool), np.empty(shape, bool), np.empty(shape, bool))
    return model, data


def _uv_map(uv):
    finite = np.isfinite(uv).all(axis=(1, 2))
    coords = np.where(finite[:, None, None], uv, 0)
    delta = coords[:, 1:] - coords[:, :1]
    scale = np.max(np.abs(delta), axis=2)
    scale[scale == 0] = 1
    first, second = np.moveaxis(delta / scale[..., None], 1, 0)
    det = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    regular = np.abs(det) > _EPS
    return np.column_stack((1 / scale, second[:, 1], -first[:, 1], -second[:, 0], first[:, 0],
                            1 / np.where(regular, det, 1), regular, np.sign(det)))


def _maximum(cx, vector):
    negative = cx.binary('abs', vector)
    cx.issue('neg', negative, negative)
    size = cx.temp(vector.shape[0], 1)
    cx.issue('min_cols', size, negative)
    cx.release(negative)
    cx.issue('neg', size, size)
    return size


def _scaled(cx, vector):
    size = _maximum(cx, vector)
    nonzero = cx.binary('ge', size, 2.**-149)
    inverse = emit_recip_or(cx, size, nonzero, 1.)
    result = _scale(cx, inverse, vector)
    _release(cx, size, nonzero, inverse)
    return result


def _unit(cx, vector):
    scaled = _scaled(cx, vector)
    square = emit_dot3(cx, scaled, scaled)
    positive = cx.binary('ge', square, 0.5)
    safe = cx.select(positive, square, 1.)
    inverse = emit_rsqrt(cx, safe)
    result = _scale(cx, inverse, scaled)
    _release(cx, scaled, square, positive, safe, inverse)
    return result


def _masked(cx, mask, vector):
    result = cx.binary('fill', vector, 0.)
    for col in range(vector.shape[1]):
        cx.issue('copy_if', result.cols(col), vector.cols(col), mask)
    return result


def _reduce(cx, labels, values):
    sums = cx.temp(int(labels.max()) + 1, values.shape[1])
    cx.issue('fill', sums, sums, 0.)
    _conv.scatter_add_static(cx, sums, labels, values)
    result = _conv.gather_static(cx, sums, labels)
    cx.release(sums)
    return result


def _finite(cx, vector):
    magnitude = cx.binary('mask_bits', vector, 0x7fffffff)
    finite = cx.binary('lt', magnitude, float('inf'))
    result = cx.temp(vector.shape[0], 1)
    cx.issue('min_cols', result, finite)
    _release(cx, magnitude, finite)
    return result


def _faces(cx, model, coefficients):
    points = _conv.gather_static(cx, cx.fields['nodes'], model.tri.ravel())
    cx.issue('copy', cx.fields['position'], points)
    cx.release(points)
    vertices = [_conv.gather_static(cx, cx.fields['nodes'], ids) for ids in model.tri.T]
    packed = _join(cx, *vertices)
    _release(cx, *vertices)
    finite = _finite(cx, packed)
    safe = _masked(cx, finite, packed)
    _release(cx, finite, packed)
    first, second = (cx.binary('sub', safe.cols(col, 3), safe.cols(0, 3)) for col in (3, 6))
    cx.release(safe)
    area = emit_cross(cx, first, second)
    finite = _finite(cx, area)
    size = _maximum(cx, area)
    valid = cx.binary('ge', size, 2.**-149)
    cx.issue('mul', valid, valid, finite)
    cx.issue('copy', cx.fields['face_valid'], valid)
    clean = _masked(cx, valid, area)
    _release(cx, area, finite, size)
    edges = [_masked(cx, valid, edge) for edge in (first, second)]
    _release(cx, first, second)
    directions = [_scaled(cx, edge) for edge in edges]
    facing = emit_cross(cx, *directions)
    _release(cx, *directions)
    rhs = [_scale(cx, coefficients.cols(index), edge) for index, edge in enumerate(edges)]
    _release(cx, *edges)
    gradients = []
    for col in (2, 4):
        left = _scale(cx, coefficients.cols(col), rhs[0])
        right = _scale(cx, coefficients.cols(col + 1), rhs[1])
        cx.issue('add', left, left, right)
        gradients.append(_scale(cx, coefficients.cols(6), left))
        _release(cx, left, right)
    packed = _join(cx, *gradients)
    _release(cx, *gradients, *rhs)
    return clean, valid, facing, packed


def _above_eps(cx, value):
    magnitude = cx.binary('abs', value)
    threshold = cx.binary('fill', value, _EPS)
    result = cx.binary('greater', magnitude, threshold)
    _release(cx, magnitude, threshold)
    return result


def emit(cx, model, coefficients):
    fields = cx.fields
    faces = np.arange(model.tri.size) // 3
    area, valid, facing, gradients = _faces(cx, model, coefficients)
    corners = _conv.gather_static(cx, area, faces)
    sums = _reduce(cx, model.smooth, corners)
    normals = _unit(cx, sums)
    active = _conv.gather_static(cx, valid, faces)
    size = _maximum(cx, normals)
    nonzero = cx.binary('ge', size, 2.**-149)
    cx.issue('mul', active, active, nonzero)
    cx.issue('copy', fields['normal_valid'], active)
    normal = _masked(cx, active, normals)
    cx.issue('copy', fields['normal'], normal)
    _release(cx, area, valid, corners, sums, normals, active, size, nonzero, normal)

    axis = _unit(cx, fields['normal'])
    directions = _conv.gather_static(cx, facing, faces)
    dot = emit_dot3(cx, directions, axis)
    flags = _conv.gather_static(cx, coefficients.cols(7, 2), faces)
    usable = _above_eps(cx, dot)
    cx.issue('mul', usable, usable, flags.cols(0))
    cx.issue('mul', dot, dot, flags.cols(1))
    mirrored = cx.binary('lt', dot, 0.)
    forward = cx.binary('ge', dot, 0.)
    _release(cx, directions, facing, dot, flags)
    raw = _conv.gather_static(cx, gradients, faces)
    cx.release(gradients)
    selected = cx.binary('fill', raw, 0.)
    for side in (forward, mirrored):
        cx.issue('mul', side, side, usable)
        parts = _masked(cx, side, raw)
        total = _reduce(cx, model.chart, parts)
        for col in range(6):
            cx.issue('copy_if', selected.cols(col), total.cols(col), side)
        _release(cx, parts, total, side)
    cx.release(raw)
    along_u = _unit(cx, selected.cols(0, 3))
    along_v = _unit(cx, selected.cols(3, 3))
    perpendicular = emit_cross(cx, axis, along_u)
    orientation = emit_dot3(cx, perpendicular, along_v)
    projected = emit_cross(cx, perpendicular, axis)
    _release(cx, selected, along_u, along_v, perpendicular, axis)
    tangent = _unit(cx, projected)
    good = _above_eps(cx, orientation)
    cx.issue('mul', good, good, usable)
    cx.issue('copy', fields['tangent_valid'], good)
    signed = cx.binary('lt', orientation, 0.)
    cx.issue('scale', signed, signed, -2.)
    cx.issue('offset', signed, signed, 1.)
    cx.issue('mul', fields['handedness'], signed, good)
    result = _masked(cx, good, tangent)
    cx.issue('copy', fields['tangent'], result)
    _release(cx, projected, tangent, good, usable, orientation, signed, result)


def build(model, G=1):
    cx = _conv.Context(G)
    count = model.tri.size
    cx.fields['nodes'] = cx.temp(model.vertices, 3)
    for name, width in zip(BINDING.writes, (3, 3, 3, 1, 2, 1, 1, 1, 1), strict=True):
        dtype = nl.int32 if name == 'node_id' or name.endswith('_valid') else nl.float32
        cx.fields[name] = cx.temp(len(model.tri) if name == 'face_valid' else count, width, dtype)
    coefficients = cx.temp(len(model.tri), 9)
    emit(cx, model, coefficients)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    constants = (model.uv.reshape(count, 2), model.tri.astype(np.int32).reshape(count, 1), _uv_map(model.uv))
    indices = (cx.fields['uv'].slot, cx.fields['node_id'].slot, coefficients.slot)
    values = tuple(np.broadcast_to(array, shapes[index]).copy()
                   for array, index in zip(constants, indices, strict=True))
    cx.instructions['DMA'] = 1 + len(values) + len(BINDING.writes)

    @nki.jit
    def kernel(nodes):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[0], src=nodes)
        for index in range(3):
            nisa.dma_copy(dst=slots[indices[index]], src=_conv.shared_constant(values[index]))
        _conv.execute_ops(slots, ops)
        outputs = []
        for index in range(1, 10):
            output = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            outputs.append(output)
        return tuple(outputs)

    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:1])


def deformed_surface_export(position, tri, smoothing_group, uv, seam):
    model, data = bind(position, tri, smoothing_group, uv, seam)
    if data.nenv and tri.size:
        data, _ = _conv.run_segment(model, data, BINDING.segment)
    static = (data.uv[0].copy(), data.node_id[0].copy()) if data.nenv else (uv.reshape(-1, 2).copy(), tri.flatten())
    return DeformedSurfaceExport(data.position, data.normal, data.tangent, data.handedness, *static,
                                 data.face_valid, data.normal_valid, data.tangent_valid)
