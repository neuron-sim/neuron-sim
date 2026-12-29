"""Resident screen-space occlusion with twelve parallel probes per receiver."""

from math import pi
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.ray_extra import kernel as _ray_extra
from neuron_sim.primitives.ray_prim import kernel as _ray_prim
from neuron_sim.primitives import prim_recip, prim_rsqrt, prim_trig
from neuron_sim.render.texture.screen_occlusion.reference import lenses
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('screen_occlusion', ('raster_depth', 'raster_normal', 'cam_fovy', 'cam_xmat'),
                  ('raw', 'filtered', 'valid_count'))
_Data = make_data_class(BINDING.reads + BINDING.writes)
TILE = 32


class Spec(NamedTuple):
    """The build constants. ``lens``: None, or per camera None (drawn from its ``cam_fovy`` input) or a calibrated
    camera's ``(fx, fy, cx, cy)`` in pixels (``reference.lenses``), which the kernel takes as constants."""
    cameras: int
    height: int
    width: int
    radius: float
    bias: float
    lens: tuple | None = None


class ScreenOcclusion(NamedTuple):
    raw: np.ndarray
    filtered: np.ndarray
    valid_count: np.ndarray


def bind(raster_depth, raster_normal, cam_fovy, cam_xmat, *, radius=1., bias=.01, lens=None):
    if raster_depth.dtype != np.float32:
        raise TypeError('expected float32 depth')
    envs, cameras, height, width = raster_depth.shape
    if min(height, width) < 1 or raster_normal.shape != (*raster_depth.shape, 3):
        raise ValueError('expected nonempty depth maps and matching normals')
    angles = np.asarray(cam_fovy, np.float32)
    rotation = np.asarray(cam_xmat, np.float32)
    if angles.shape != (cameras,) or not all(0 < angle < 180 for angle in angles):
        raise ValueError('expected 0 < cam_fovy < 180 per camera')
    if rotation.shape != (envs, cameras, 3, 3):
        raise ValueError('expected a rotation per view')
    radius, bias = float(np.float32(radius)), float(np.float32(bias))
    if not (0 < radius < np.inf and 0 <= bias < np.inf):
        raise ValueError('expected finite positive radius and finite nonnegative bias')
    data = _Data(envs, np.float32, raster_depth, np.asarray(raster_normal, np.float32),
                 np.broadcast_to(angles, (envs, cameras)), rotation, np.empty_like(raster_depth),
                 np.empty_like(raster_depth), np.empty_like(raster_depth, dtype=np.int32))
    return Spec(cameras, height, width, radius, bias, lenses(lens, cameras)), data


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if kind == 'grid':
            height, width, vertical = right
            nisa.iota(dst=dst, pattern=[[0, dst.shape[1]], [vertical, height], [1 - vertical, width]])
        elif kind == 'finite':
            nisa.activation(dst=dst, data=src, op=nl.is_finite)
        elif kind == 'expand':
            nisa.tensor_copy(dst=dst, src=src.broadcast(3, dst.shape[3]), engine=nisa.vector_engine)
        elif kind == 'sample':
            indices = _conv._view(slots, right)
            for group in range(dst.shape[1]):
                nisa.nc_n_gather(dst=dst[:, group, :, :], data=src[:, group, :, 0], indices=indices[:, group, :, :])
        else:
            _conv.execute_ops(slots, (instruction,))


class _Work(_ray_extra._Math):
    def custom(self, kind, source, right=None, width=None):
        tile = self.keep(self.cx.temp(source.shape[0], width or source.shape[1]))
        self.cx.ops.append((kind, tile.ref(), source.ref(), right))
        self.cx.instructions[{'grid': 'GpSimd', 'finite': 'Scalar', 'expand': 'Vector'}[kind]] += 1
        return tile

    def wide(self, value):
        return self.custom('expand', value, width=12)

    def inv(self, value):
        return self.keep(prim_recip.emit_recip(self.cx, value, seed=_ray_prim._exact_seed, steps=0))

    def positive(self, value):
        return self.op('greater', value, self.const(value, 0))

    def mean(self, total, count):
        return self.op('mul', total, self.inv(self.select(self.positive(count), count, 1.)))

    def floor(self, value):
        rounded = self.keep(self.cx.temp(*value.shape, nl.int32))
        self.cx.issue('copy', rounded, value)
        return self.op('sub', rounded, self.op('greater', rounded, value))


def _frame(cx, world, rotation, depth):
    work = _Work(cx)
    finite = work.custom('finite', world)
    clean = work.select(finite, world, 0.)
    local = work.keep(cx.temp(*world.shape))
    for col in range(3):
        terms = [work.op('mul_rows', clean.cols(axis), rotation.cols(3 * axis + col)) for axis in range(3)]
        cx.issue('add', local.cols(col), work.op('add', terms[0], terms[1]), terms[2])
    normal, length = prim_rsqrt.emit_normalize3(cx, local)
    work.keep(length)
    valid = work.all(work.positive(depth), work.op('ge', length, 1e-15), *(finite.cols(col) for col in range(3)))
    axis = work.keep(cx.temp(*world.shape))
    cx.issue('fill', axis, axis, 0.)
    magnitude = work.op('abs', normal.cols(2))
    cx.issue('lt', axis.cols(2), magnitude, .9)
    cx.issue('ge', axis.cols(1), magnitude, .9)
    tangent, size = prim_rsqrt.emit_normalize3(cx, work.keep(_math.emit_cross(cx, axis, normal)))
    cx.release(size)
    work.finish(valid)
    return valid, tangent, _math.emit_cross(cx, normal, tangent), normal


def _coefficients(cx):
    basis = tuple(cx.temp(1, 12) for _ in range(3))
    for ring, (along, across, rise) in enumerate(((.3, 0., .25), (.43, .43, .32), (.88, 0., .12))):
        for quarter in range(4):
            for tile, value in zip(basis, (along, across, rise), strict=True):
                part = tile.cols(4 * ring + quarter)
                cx.issue('fill', part, part, value)
            along, across = -across, along
    return basis


class _Optics(NamedTuple):
    """One camera's pixel pitch per axis and optical axis (column, row from the top-left corner). A fovy camera's
    pitch is its (1, 1) tile computed from ``cam_fovy`` (the same tile for both axes); a calibrated camera's are
    the constants 1/fx and 1/fy."""
    pitch_x: object
    pitch_y: object
    centre_x: float
    centre_y: float


def _times(work, value, pitch, wide=False):
    """``value`` times a pitch: a constant, or a (1, 1) tile multiplied into every row (expanded to the probes)."""
    if isinstance(pitch, float):
        return work.op('scale', value, pitch)
    return work.op('mul_rows', value, work.wide(pitch) if wide else pitch)


def _project(cx, spec, basis, frame, position, optics):
    valid, *axes = frame
    probes = []
    for col, origin in enumerate(position):
        work = _Work(cx)
        terms = [work.op('mul_rows', work.wide(axis.cols(col)), coeff)
                 for axis, coeff in zip(axes, basis, strict=True)]
        offset = work.op('add', work.op('add', terms[0], terms[1]), terms[2])
        probe = work.op('add', work.wide(origin), work.op('scale', offset, spec.radius))
        work.finish(probe)
        probes.append(probe)
    work = _Work(cx)
    axial = work.op('neg', probes[2])
    front = work.positive(axial)
    safe = work.select(front, axial, 1.)
    inverse = work.inv(_times(work, safe, optics.pitch_x, wide=True))
    inverse_y = inverse if optics.pitch_y is optics.pitch_x else work.inv(_times(work, safe, optics.pitch_y))
    col = work.op('offset', work.op('mul', probes[0], inverse), optics.centre_x)
    row = work.op('offset', work.op('mul', work.op('neg', probes[1]), inverse_y), optics.centre_y)
    inside = work.all(work.wide(valid), front, work.op('ge', col, 0.), work.op('lt', col, float(spec.width)),
                      work.op('ge', row, 0.), work.op('lt', row, float(spec.height)))
    for probe in probes:
        cx.release(probe)
    work.finish(axial, inside, col, row)
    return axial, inside, col, row


def _sample(cx, spec, projected, depth, optics):
    work = _Work(cx)
    axial, inside, col, row = map(work.keep, projected)
    horizontal, vertical = (work.floor(work.select(inside, value, 0.)) for value in (col, row))
    index = work.keep(cx.temp(*row.shape, nl.uint32))
    cx.issue('add', index, work.op('scale', vertical, float(spec.width)), horizontal)
    sampled = work.keep(cx.temp(*row.shape))
    cx.ops.append(('sample', sampled.ref(), depth.ref(), index.ref()))
    cx.instructions['GpSimd'] += cx.G
    usable = work.all(inside, work.positive(sampled))
    before = work.op('greater', axial, work.op('offset', sampled, spec.bias))
    right = work.op('offset', horizontal, .5 - optics.centre_x)
    up = work.op('offset', work.op('neg', vertical), optics.centre_y - .5)
    if isinstance(optics.pitch_x, float):
        surface = [work.op('mul', sampled, work.op('scale', coord, pitch))
                   for coord, pitch in ((right, optics.pitch_x), (up, optics.pitch_y))]
    else:
        step = work.wide(optics.pitch_x)
        surface = [work.op('mul', sampled, work.op('mul_rows', coord, step)) for coord in (right, up)]
    surface.append(work.op('neg', sampled))
    work.finish(usable, before, *surface)
    return usable, before, surface


def _accumulate(cx, spec, position, normal, sampled, raw, count):
    work = _Work(cx)
    usable, before, surface = sampled
    delta = [work.op('sub', work.keep(hit), work.wide(origin))
             for hit, origin in zip(surface, position, strict=True)]
    elevation = work.dot(delta, [work.wide(normal.cols(axis)) for axis in range(3)])
    above = work.op('greater', elevation, work.const(elevation, spec.bias))
    blocked = work.all(work.keep(usable), work.keep(before), above)
    squared = work.dot(delta, delta)
    work.finish(usable, blocked, squared)
    work = _Work(cx)
    safe = work.select(work.positive(squared), squared, 1.)
    inverse = work.keep(prim_rsqrt.emit_rsqrt(cx, safe, seed=_ray_prim._exact_rsqrt_seed, steps=0))
    distance = work.op('mul', work.keep(squared), inverse)
    weight = work.op('offset', work.op('scale', distance, -1 / spec.radius), 1.)
    accepted = work.all(work.keep(blocked), work.positive(weight))
    total, taps = (work.keep(cx.temp(*raw.shape)) for _ in range(2))
    cx.issue('sum_cols', total, work.select(accepted, weight, 0.))
    cx.issue('sum_cols', taps, work.keep(usable))
    cx.issue('copy', count, taps)
    cx.issue('copy', raw, work.mean(total, taps))
    work.finish()


def _filter(cx, spec, depth, normal, col, raw, count, filtered):
    active = cx.binary('ge', count, 1.)
    total = cx.binary('fill', raw, 0.)
    weights = cx.binary('fill', raw, 0.)
    for vertical in (-1, 0, 1):
        for horizontal in (-1, 0, 1):
            if abs(vertical) >= spec.height or abs(horizontal) >= spec.width:
                continue
            shift = vertical * spec.width + horizontal
            length = raw.shape[0] - abs(shift)
            center, neighbor = max(0, -shift), max(0, shift)
            work = _Work(cx)
            shifted = []
            for source in (normal, depth, active, raw):
                if shift:
                    tile = work.const(source, 0.)
                    cx.issue('copy', tile.rows(center, length), source.rows(neighbor, length))
                    shifted.append(tile)
                else:
                    shifted.append(source)
            other_normal, other_depth, other_active, other_raw = shifted
            dot = work.keep(_math.emit_dot3(cx, normal, other_normal))
            change = work.op('sub', depth, other_depth)
            keep = work.all(active, other_active, work.op('ge', dot, .8),
                            work.op('le', work.op('abs', change), spec.radius / 4))
            if horizontal:
                edge = work.op('ge', col, 1.) if horizontal < 0 else work.op('lt', col, float(spec.width - 1))
                keep = work.all(keep, edge)
            weight = work.op('scale', keep, float((2 - abs(vertical)) * (2 - abs(horizontal))))
            cx.issue('add', total, total, work.op('mul', weight, other_raw))
            cx.issue('add', weights, weights, weight)
            work.finish()
    work = _Work(cx)
    cx.issue('copy', filtered, work.mean(total, weights))
    work.finish()
    for tile in (active, total, weights):
        cx.release(tile)


def emit(cx, spec):
    size = spec.width * spec.height
    fields = cx.fields
    outer = _Work(cx)
    angles = outer.op('scale', fields['cam_fovy'], pi / 360)
    sine, cosine = map(outer.keep, prim_trig.emit_sincos(cx, angles))
    pitches = outer.op('scale', outer.op('mul', sine, outer.inv(cosine)), 2 / spec.height)
    grid = fields['raster_depth'].rows(0, size)
    col, row = (outer.custom('grid', grid, (spec.height, spec.width, axis)) for axis in (0, 1))
    right = outer.op('offset', col, .5 - spec.width / 2)
    up = outer.op('offset', outer.op('neg', row), spec.height / 2 - .5)
    basis = tuple(map(outer.keep, _coefficients(cx)))
    for camera in range(spec.cameras):
        view = _Work(cx)
        depth, world, raw, filtered, count = (fields[name].rows(camera * size, size) for name in
                                               ('raster_depth', 'raster_normal', *BINDING.writes))
        depth = view.select(view.all(view.custom('finite', depth), view.positive(depth)), depth, 0.)
        frame = tuple(map(view.keep, _frame(cx, world, fields['cam_xmat'].rows(camera, 1), depth)))
        lens = None if spec.lens is None else spec.lens[camera]
        if lens is None:
            pitch = pitches.rows(camera, 1)
            optics = _Optics(pitch, pitch, spec.width / 2, spec.height / 2)
            position = [view.op('mul', depth, view.op('mul_rows', coord, pitch)) for coord in (right, up)]
        else:
            fx, fy, centre_x, centre_y = lens
            optics = _Optics(1 / fx, 1 / fy, centre_x, centre_y)
            coords = (view.op('offset', col, .5 - centre_x), view.op('offset', view.op('neg', row), centre_y - .5))
            position = [view.op('mul', depth, view.op('scale', coord, pitch))
                        for coord, pitch in zip(coords, optics[:2], strict=True)]
        position.append(view.op('neg', depth))
        for start in range(0, size, TILE):
            length = min(TILE, size - start)
            local = [tile.rows(start, length) for tile in frame]
            origins = [tile.rows(start, length) for tile in position]
            projected = _project(cx, spec, basis, local, origins, optics)
            sampled = _sample(cx, spec, projected, depth, optics)
            _accumulate(cx, spec, origins, local[-1], sampled, raw.rows(start, length), count.rows(start, length))
        _filter(cx, spec, depth, frame[-1], col, raw, count, filtered)
        view.finish()
    outer.finish()


def build(m: Spec, G=1) -> _conv.Kernel:
    cx = _conv.Context(G)
    pixels = m.cameras * m.height * m.width
    sizes = ((pixels, 1), (pixels, 3), (m.cameras, 1), (m.cameras, 9), *((pixels, 1),) * 3)
    for name, size in zip(BINDING.reads + BINDING.writes, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name == 'valid_count' else nl.float32)
    cx.instructions['DMA'] = len(sizes)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(raster_depth, raster_normal, cam_fovy, cam_xmat):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (raster_depth, raster_normal, cam_fovy, cam_xmat)
        for index in range(4):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        execute_ops(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in range(4, 7)]
        for index in range(3):
            nisa.dma_copy(dst=outputs[index], src=slots[index + 4])
        return outputs[0], outputs[1], outputs[2]

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:4])


def screen_occlusion(raster_depth, raster_normal, cam_fovy, cam_xmat, *, radius=1., bias=.01, lens=None):
    spec, data = bind(raster_depth, raster_normal, cam_fovy, cam_xmat, radius=radius, bias=bias, lens=lens)
    if data.raw.size:
        data = build(spec).simulate(data)
    return ScreenOcclusion(*(getattr(data, name) for name in BINDING.writes))
