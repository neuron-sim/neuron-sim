"""Same-frame depth pyramid, conservative box tests and stable instance submission."""

from collections import namedtuple
from dataclasses import dataclass, field
from itertools import product

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.render.export.render_draw_batches import kernel as render_draw_batches
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('render_occlusion_hierarchy',
                  ('world_aabb', 'visible', 'instance_id', 'world_to_clip', 'depth', 'valid'),
                  ('visible', 'level', 'source', 'instance_id', 'count', 'hierarchy'))
Frame = make_data_class(BINDING.reads)
Submission = namedtuple('Submission', BINDING.writes)


@dataclass(frozen=True)
class OcclusionSpec:
    instances: int
    cameras: int
    height: int
    width: int
    _kernels: dict = field(default_factory=dict, compare=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]

    def levels(self):
        height, width, offset = self.height, self.width, 0
        while True:
            yield offset, height, width
            if height == width == 1:
                break
            offset += height * width
            height, width = (height + 1) // 2, (width + 1) // 2


def bind(world_aabb, visible, instance_id, world_to_clip, depth, valid):
    bounds, matrices, image = map(np.asarray, (world_aabb, world_to_clip, depth))
    if any(value.dtype != np.float32 for value in (bounds, matrices, image)):
        raise TypeError('expected float32 bounds, matrices and depth')
    env, cameras, height, width = image.shape
    instances = bounds.shape[1]
    mask, hits = np.asarray(visible, bool), np.asarray(valid, bool)
    if (min(height, width) < 1 or bounds.shape != (env, instances, 6) or hits.shape != image.shape
            or matrices.shape != (env, cameras, 4, 4) or mask.shape != (env, cameras, instances)):
        raise ValueError('inconsistent occlusion input shapes')
    ids = np.broadcast_to(np.asarray(instance_id, np.int32), (env, instances))
    spec = OcclusionSpec(instances, cameras, height, width)
    return spec, Frame(env, np.float32, bounds, mask, ids, matrices, image, hits)


@dataclass(kw_only=True)
class OcclusionKernel(_conv.Kernel):
    spec: OcclusionSpec

    def batches(self, frame):
        if frame.dtype != np.float32:
            raise TypeError('expected float32 frame')
        for start in range(0, frame.nenv, 128 * self.G):
            rows = np.arange(start, start + 128 * self.G)
            rows[rows >= frame.nenv] = 0
            yield tuple(np.ascontiguousarray(value[rows], dtype).reshape(shape)
                        if value.size else np.zeros(shape, dtype)
                        for value, shape, dtype in zip((getattr(frame, key) for key in self.reads), self.shapes,
                                                       self.dtypes, strict=True))

    def execute(self, frame, launch):
        env, cameras, size = frame.visible.shape
        levels = tuple(self.spec.levels())
        tails = ((size,),) * 4 + ((), (levels[-1][0] + 1,))
        arrays = [np.empty((env, cameras, *tail), dtype)
                  for tail, dtype in zip(tails, (bool, *(np.int32,) * 4, np.float32), strict=True)]
        batch = 128 * self.G
        for number, inputs in enumerate(self.batches(frame)):
            for array, result in zip(arrays, launch(*inputs), strict=True):
                part = array[number * batch:(number + 1) * batch]
                if part.size:
                    part[:] = result.reshape(batch, *array.shape[1:])[:len(part)]
        pyramid = arrays.pop()
        images = tuple(pyramid[..., start:start + height * width].reshape(env, cameras, height, width)
                       for start, height, width in levels)
        return Submission(*arrays, images)

    def simulate(self, frame):
        return self.execute(frame, self.simulate_batch)


def _execute(slots, ops):
    for kind, dest, left, right in ops:
        if kind in ('maximum', 'minimum'):
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.maximum if kind == 'maximum' else nl.minimum,
                               engine=nisa.vector_engine)
        elif kind == 'expand':
            _convex.execute_ops(slots, ((kind, dest, left, right),))
        else:
            render_draw_batches._execute(slots, ((kind, dest, left, right),))


class _Work(_convex._Work):
    def cast(self, value, dtype=nl.float32):
        result = self.temp(*value.shape, dtype)
        self.cx.issue('copy', result, value)
        return result

    def gather(self, source, addresses):
        result = self.temp(*addresses.shape, self.cx.dtypes[source.slot])
        self.cx.ops.append(('gather', result.ref(), source.ref(), addresses.ref()))
        self.cx.instructions['GpSimd'] += self.cx.G
        return result

    def pair(self, kind, left, right):
        return self.extra(kind, self.temp(*left.shape), left, right)

    def minimum(self, value):
        result = self.temp(value.shape[0], 1)
        self.cx.issue('min_cols', result, value)
        return result

    def floor(self, value):
        rounded = self.cast(self.cast(value, nl.int32))
        return self.op('sub', rounded, self.op('greater', rounded, value))


def _pyramid(work, depth, valid, pyramid, levels, indices):
    op = work.op
    positive = op('greater', depth, op('fill', depth, 0.))
    hits = op('mul', work.cast(valid), op('mul', positive, op('lt', depth, float('inf'))))
    base = pyramid.rows(0, depth.shape[0])
    work.cx.issue('fill', base, base, float('inf'))
    work.cx.issue('copy_if', base, depth, hits)
    work.keep()
    cursor = 0
    for start, height, width in levels[1:]:
        size = height * width
        built = pyramid.rows(0, start)
        children = [work.gather(built, indices.rows(cursor + child * size, size)) for child in range(4)]
        largest = work.pair('maximum', work.pair('maximum', *children[:2]), work.pair('maximum', *children[2:]))
        work.cx.issue('copy', pyramid.rows(start, size), largest)
        work.keep()
        cursor += 4 * size


def _project(work, spec, boxes, matrix, visible, signs):
    op = work.op
    corners = [op('add', boxes.cols(axis), op('mul', boxes.cols(3 + axis), signs.rows(axis, 1)))
               for axis in range(3)]
    coords = []
    for row in range(4):
        terms = [op('mul', corner, matrix.rows(row, 1).cols(axis)) for axis, corner in enumerate(corners)]
        coords.append(op('add', op('add', op('add', terms[0], terms[1]), terms[2]), matrix.rows(row, 1).cols(3)))
        work.keep(*corners, *coords)
    axial = coords[3]
    nearest = work.minimum(axial)
    safe = op('greater', axial, op('fill', axial, 0.))
    safe = op('mul', safe, op('greater', coords[2], op('neg', axial)))
    for coord in coords:
        safe = op('mul', safe, op('lt', op('abs', coord), float('inf')))
        work.keep(*coords, nearest, safe)
    active = op('mul', visible, work.minimum(safe))
    distance = work.choose(active, axial, 1.)
    work.keep(*coords[:2], nearest, active, distance)
    divisor = work.divisor(distance)
    bounds = []
    for axis, length in enumerate((spec.width, spec.height)):
        value = work.choose(active, coords[axis], 0.)
        clipped = work.pair('maximum', op('neg', distance), work.pair('minimum', value, distance))
        work.keep(*coords[axis + 1:2], nearest, active, distance, *divisor, *bounds, clipped)
        ndc = work.divide(clipped, divisor)
        work.keep(*coords[axis + 1:2], nearest, active, distance, *divisor, *bounds, ndc)
        pixels = op('scale', op('offset', op('neg', ndc) if axis else ndc, 1.), length / 2.)
        low = work.floor(work.minimum(pixels))
        high = op('neg', work.floor(work.minimum(op('neg', pixels))))
        bounds.extend((low, high))
        work.keep(*coords[axis + 1:2], nearest, active, distance, *divisor, *bounds)
    work.keep(nearest, active, *bounds)
    return nearest, active, bounds


def _query(work, levels, pyramid, nearest, active, bounds, visible, level):
    op = work.op
    left, right, top, bottom = bounds
    width, height = op('sub', right, left), op('sub', bottom, top)
    span = work.pair('maximum', width, height)
    query = op('mul', active, op('ge', work.pair('minimum', width, height), 1.))
    number = op('fill', span, 0.)
    scale = op('fill', span, 1.)
    stride = op('fill', span, float(levels[0][2]))
    offset = op('fill', span, 0.)
    for index, (start, _, columns) in enumerate(levels[1:], 1):
        larger = op('ge', span, float((1 << (index - 1)) + 1))
        for target, value in ((number, index), (scale, 2.**-index), (stride, columns), (offset, start)):
            work.cx.issue('copy_if', target, op('fill', span, float(value)), larger)
        work.keep(nearest, *bounds, span, query, number, scale, stride, offset)
    work.cx.issue('copy', level, work.choose(query, number, -1.))

    def cell(edge):
        return work.floor(op('mul', work.choose(query, edge, 0.), scale))

    columns = (cell(left), cell(op('offset', right, -1.)))
    work.keep(nearest, top, bottom, *columns, query, scale, stride, offset)
    rows = (cell(top), cell(op('offset', bottom, -1.)))
    farthest = op('fill', query, 0.)
    work.keep(nearest, *columns, *rows, query, stride, offset, farthest)
    for row in rows:
        base = op('add', offset, op('mul', row, stride))
        for col in columns:
            index = work.cast(op('add', base, col), nl.uint32)
            farthest = work.pair('maximum', farthest, work.gather(pyramid, index))
        work.keep(nearest, *columns, *rows, query, stride, offset, farthest)
    keep = op('sub', visible, op('mul', query, op('greater', nearest, farthest)))
    work.keep(keep)
    return keep


def _pack(work, keep, ids, ordinal, source, packed, count):
    cx, op = work.cx, work.op
    size = keep.shape[0]
    prefix = work.extra('scan', work.temp(size, 1), keep, op('fill', keep, 1.))
    cx.instructions['Vector'] += cx.G - 1
    cx.issue('copy', count, prefix.rows(size - 1, 1))
    rank = op('mul', prefix, keep)
    weights = op('offset', ordinal, 1.)
    step = max(1, 2048 // (size * cx.G))
    for start in range(0, size, step):
        length = min(step, size - start)
        shape = (length, size)
        slots = work.expand(weights.rows(start, length), shape)
        ranks = work.extra('across', work.temp(*shape), rank)
        matches = work.pair('match', slots, ranks)
        values = work.extra('across', work.temp(*shape), weights)
        selected = work.temp(length, 1)
        cx.issue('sum_cols', selected, op('mul', matches, values))
        index = op('offset', selected, -1.)
        cx.issue('copy', source.rows(start, length), index)
        valid = op('ge', index, 0.)
        addresses = work.cast(op('mul', valid, index), nl.uint32)
        target = packed.rows(start, length)
        cx.issue('fill', target, target, -1)
        cx.issue('copy_if', target, work.gather(ids, addresses), valid)
        work.keep(rank, weights)
    work.keep()


def emit(cx, spec, constants):
    fields = cx.fields
    levels = tuple(spec.levels())
    size = max(1, spec.instances)
    pixels, cells = spec.height * spec.width, levels[-1][0] + 1
    signs, indices, ordinal = constants
    for camera in range(max(1, spec.cameras)):
        def view(name, length=size, camera=camera):
            return fields[name].rows(camera * length, length)

        work = _Work(cx)
        pyramid = view('hierarchy', cells)
        _pyramid(work, view('depth', pixels), view('valid', pixels), pyramid, levels, indices)
        visible = cx.binary('copy', view('visible'))
        nearest, active, bounds = _project(work, spec, fields['world_aabb'], view('world_to_clip', 4), visible, signs)
        keep = _query(work, levels, pyramid, nearest, active, bounds, visible, view('level'))
        cx.release(visible)
        cx.issue('copy', view('out_visible'), keep)
        _pack(work, keep, fields['instance_id'], ordinal, view('source'), view('out_instance_id'), view('count', 1))


def _build(spec, group):
    cx = _conv.Context(group)
    size, cameras = max(1, spec.instances), max(1, spec.cameras)
    levels = tuple(spec.levels())
    pixels = cameras * spec.height * spec.width
    inputs = ((size, 6), (cameras * size, 1), (size, 1), (cameras * 4, 4), (pixels, 1), (pixels, 1))
    types = (np.float32, np.int32, np.int32, np.float32, np.float32, np.int32)
    for name, shape, dtype in zip(BINDING.reads, inputs, types, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.float32 if dtype == np.float32 else nl.int32)
    lengths = (size,) * 4 + (1, levels[-1][0] + 1)
    for name, length in zip(BINDING.writes, lengths, strict=True):
        key = 'out_' + name if name in BINDING.reads else name
        cx.fields[key] = cx.temp(cameras * length, 1, nl.float32 if name == 'hierarchy' else nl.int32)
    addresses = []
    for (start, height, width), (_, rows, columns) in zip(levels[:-1], levels[1:], strict=True):
        for dy, dx in product(range(2), repeat=2):
            addresses.extend(start + min(2 * row + dy, height - 1) * width + min(2 * col + dx, width - 1)
                             for row in range(rows) for col in range(columns))
    signs = np.array(list(product((-1, 1), repeat=3)), np.float32).T
    tables = (signs, np.asarray(addresses or [0], np.uint32)[:, None], np.arange(size, dtype=np.float32)[:, None])
    constants = tuple(cx.temp(*table.shape, dtype) for table, dtype in zip(
        tables, (nl.float32, nl.uint32, nl.float32), strict=True))
    values = tuple(np.broadcast_to(table, cx.shapes[tile.slot]).copy()
                   for table, tile in zip(tables, constants, strict=True))
    emit(cx, spec, constants)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 15

    @nki.jit
    def kernel(world_aabb, visible, instance_id, world_to_clip, depth, valid):
        slots = [nl.ndarray(shapes[num], dtypes[num], buffer=nl.sbuf) for num in range(len(shapes))]
        args = (world_aabb, visible, instance_id, world_to_clip, depth, valid)
        for num in range(6):
            nisa.dma_copy(dst=slots[num], src=args[num])
        for num in range(3):
            nisa.dma_copy(dst=slots[12 + num], src=_conv.shared_constant(values[num]))
        _execute(slots, ops)
        outputs = tuple(nl.ndarray(shapes[num], dtypes[num], buffer=nl.shared_hbm) for num in range(6, 12))
        for num in range(6):
            nisa.dma_copy(dst=outputs[num], src=slots[6 + num])
        return outputs

    return OcclusionKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                           kernel, shapes[:6], types, spec=spec)


def build(m: OcclusionSpec, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))
