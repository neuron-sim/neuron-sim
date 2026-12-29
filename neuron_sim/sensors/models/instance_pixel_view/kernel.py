"""Per-camera instance observations from runtime segmentation and depth rasters."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding, make_data_class


class InstancePixelView(NamedTuple):
    pixel_count: np.ndarray
    bbox: np.ndarray
    centroid: np.ndarray
    depth_count: np.ndarray
    depth_min: np.ndarray
    depth_max: np.ndarray
    depth_mean: np.ndarray


BINDING = Binding('instance_pixel_view', ('raster_geomid', 'raster_depth', 'label_to_instance', 'instance_id'),
                  InstancePixelView._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)


class Spec(NamedTuple):
    cameras: int
    height: int
    width: int
    labels: int
    queries: int


def _words(values):
    return np.ascontiguousarray(values, dtype=np.int64).view(np.int32).reshape(*values.shape, 2)


def bind(raster_geomid, raster_depth, label_to_instance, instance_id):
    if raster_geomid.ndim != 4 or raster_depth.shape != raster_geomid.shape:
        raise ValueError('expected matching (E,C,H,W) images')
    if raster_depth.dtype != np.float32:
        raise TypeError('expected float32 depth')
    if label_to_instance.ndim != 1 or instance_id.ndim != 1:
        raise ValueError('expected label_to_instance and instance_id vectors')
    if any(array.dtype.kind != 'i' for array in (raster_geomid, label_to_instance, instance_id)):
        raise TypeError('expected signed integer labels and IDs')
    if any(query < 0 for query in instance_id):
        raise ValueError('instance_id must be nonnegative')
    nenv, cameras, height, width = raster_depth.shape
    shape = (nenv, cameras, instance_id.size)
    if not height or not width:
        height = width = 1
        raster_geomid = np.full((nenv, cameras, 1, 1), -1, np.int32)
        raster_depth = np.zeros(raster_geomid.shape, np.float32)
    if not label_to_instance.size:
        label_to_instance = np.array([-1])

    def shared(values):
        return np.broadcast_to(_words(values), (nenv, values.size, 2))

    spec = Spec(cameras, height, width, label_to_instance.size, instance_id.size)
    labels = _words(raster_geomid).transpose(0, 4, 1, 2, 3)
    data = _Data(nenv, np.float32, labels, raster_depth, shared(label_to_instance), shared(instance_id),
                 np.empty(shape, np.int32), np.empty((*shape, 4), np.int32), np.empty((*shape, 2), np.float32),
                 np.empty(shape, np.int32), *(np.empty(shape, np.float32) for _ in range(3)))
    return spec, data


def _issue(cx, kind, dst, src, arg=None):
    cx.ops.append((kind, dst.ref(), src.ref(), arg))
    cx.instructions['Scalar' if kind == 'finite' else 'Vector'] += 1
    return dst


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, source, arg = instruction
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, source)
        if kind == 'xor':
            owner = _conv._view(slots, arg).broadcast(2, src.shape[2])
            nisa.tensor_tensor(dst=dst, data1=src, data2=owner, op=nl.bitwise_xor, engine=nisa.vector_engine)
        elif kind == 'equal':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=arg, engine=nisa.vector_engine)
        elif kind == 'map_label':
            match = _conv._view(slots, arg).view(nl.uint32).broadcast(2, dst.shape[2])
            nisa.tensor_copy_predicated(dst=dst, src=src.broadcast(3, dst.shape[3]), predicate=match)
        elif kind == 'finite':
            nisa.activation(dst=dst, data=src, op=nl.is_finite)
        elif kind == 'max_cols':
            nisa.tensor_reduce(dst=dst, data=src, op=nl.max, axis=(3,), engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _measure(cx, visible, depth, coords, outputs):
    count, box, center, samples, nearest, farthest, mean = outputs
    rows, pixels = visible.shape

    def reciprocal(mask, output):
        total = cx.temp(rows, 1)
        cx.issue('sum_cols', total, mask)
        cx.issue('copy', output, total)
        present = cx.binary('ge', total, 1.)
        inverse = prim_recip.emit_recip_or(cx, total, present, 0.)
        cx.release(total)
        return present, inverse

    def reduce(kind, values):
        result = cx.temp(rows, 1)
        if kind == 'max_cols':
            _issue(cx, kind, result, values)
        else:
            cx.issue(kind, result, values)
        return result

    present, inverse = reciprocal(visible, count)
    half = cx.binary('scale', present, .5)
    for axis in range(2):
        positions = cx.binary('mul_rows', visible, coords.rows(axis, 1))
        masked = cx.select(visible, positions, float(pixels + 1))
        start = reduce('min_cols', masked)
        stop = reduce('max_cols', positions)
        total = reduce('sum_cols', positions)
        cx.issue('offset', start, start, -1.)
        cx.issue('mul', box.cols(axis), start, present)
        cx.issue('copy', box.cols(axis + 2), stop)
        cx.issue('mul', total, total, inverse)
        cx.issue('sub', center.cols(axis), total, half)
        for tile in (positions, masked, start, stop, total):
            cx.release(tile)
    cx.release(half)
    cx.release(present)
    cx.release(inverse)

    valid = _issue(cx, 'finite', cx.temp(1, pixels), depth)
    positive = cx.binary('le', depth, 0.)
    cx.issue('lt', positive, positive, .5)
    cx.issue('mul', valid, valid, positive)
    clean = cx.select(valid, depth, 0.)
    measured = cx.binary('mul_rows', visible, valid)
    values = cx.binary('mul_rows', visible, clean)
    present, inverse = reciprocal(measured, samples)
    masked = cx.select(measured, values, float(np.finfo(np.float32).max))
    low = reduce('min_cols', masked)
    high = reduce('max_cols', values)
    total = reduce('sum_cols', values)
    cx.issue('mul', total, total, inverse)
    for output, value in ((nearest, low), (farthest, high), (mean, total)):
        cx.issue('fill', output, output, -1.)
        cx.issue('copy_if', output, value, present)
    for tile in (valid, positive, clean, measured, values, present, inverse, masked, low, high, total):
        cx.release(tile)


def emit(cx, model, constants):
    labels, depth, owners, queries = (cx.fields[name] for name in BINDING.reads)
    cameras, height, width, size, rows = model
    pixels = height * width
    matches = []
    for label in range(size):
        bits = _issue(cx, 'xor', cx.temp(rows, 2, nl.int32), queries, owners.rows(label, 1).ref())
        same = _issue(cx, 'equal', cx.temp(rows, 2), bits, 0)
        match = cx.temp(rows, 1)
        cx.issue('min_cols', match, same)
        matches.append(match)
        cx.release(bits)
        cx.release(same)
    for camera in range(cameras):
        visible = cx.temp(rows, pixels)
        cx.issue('fill', visible, visible, 0.)
        high_zero = _issue(cx, 'equal', cx.temp(1, pixels), labels.rows(camera + cameras, 1), 0)
        hit = cx.temp(1, pixels)
        for label, match in enumerate(matches):
            _issue(cx, 'equal', hit, labels.rows(camera, 1), label)
            _issue(cx, 'map_label', visible, match, hit.ref())
        cx.issue('mul_rows', visible, visible, high_zero)
        cx.release(high_zero)
        cx.release(hit)
        outputs = [cx.fields[name].rows(camera * rows, rows) for name in BINDING.writes]
        _measure(cx, visible, depth.rows(camera, 1), constants, outputs)
        cx.release(visible)
    for match in matches:
        cx.release(match)


def build(m: Spec, G=1) -> _conv.Kernel:
    cx = _conv.Context(G)
    pixels = m.height * m.width
    inputs = ((2 * m.cameras, pixels), (m.cameras, pixels), (m.labels, 2), (m.queries, 2))
    outputs = tuple((m.cameras * m.queries, width) for width in (1, 4, 2, 1, 1, 1, 1))
    for name, shape in zip(BINDING.reads + BINDING.writes, inputs + outputs, strict=True):
        real = name in ('raster_depth', 'centroid', 'depth_min', 'depth_max', 'depth_mean')
        cx.fields[name] = cx.temp(*shape, nl.float32 if real else nl.int32)
    coords = cx.temp(2, pixels)
    indices = np.array([[pixel % m.width + 1 for pixel in range(pixels)],
                        [pixel // m.width + 1 for pixel in range(pixels)]], dtype=np.float32)
    positions = np.broadcast_to(indices, cx.shapes[coords.slot]).copy()
    coord_slot = coords.slot
    cx.instructions['DMA'] = len(inputs) + len(outputs) + 1
    emit(cx, m, coords)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(raster_geomid, raster_depth, label_to_instance, instance_id):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        args = (raster_geomid, raster_depth, label_to_instance, instance_id)
        for index in range(4):
            nisa.dma_copy(dst=slots[index], src=args[index])
        nisa.dma_copy(dst=slots[coord_slot], src=_conv.shared_constant(positions))
        _execute(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in range(4, 11)]
        for index in range(7):
            nisa.dma_copy(dst=result[index], src=slots[index + 4])
        return result[0], result[1], result[2], result[3], result[4], result[5], result[6]

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:4], (np.int32, np.float32, np.int32, np.int32))


def run(raster_geomid, raster_depth, label_to_instance, instance_id):
    spec, data = bind(raster_geomid, raster_depth, label_to_instance, instance_id)
    if data.pixel_count.size:
        data = build(spec).simulate(data)
    return InstancePixelView(*(getattr(data, name) for name in BINDING.writes))
