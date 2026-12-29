"""Device-side blocker search and variable-footprint shadow filtering."""

from math import prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.ray_prim import kernel as _ray_prim
from neuron_sim.primitives import prim_recip
from neuron_sim.render.lighting.shadow_filter import kernel as shadow_filter
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('soft_shadow', ('pnt', 'light_matrix', 'depth', 'bias', 'valid', 'light_size', 'light_valid'),
                  ('blocker_count', 'filter_radius', 'visibility', 'projected'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


class SoftShadow(NamedTuple):
    blocker_count: np.ndarray
    filter_radius: np.ndarray
    visibility: np.ndarray
    projected: np.ndarray


def bind(pnt, light_matrix, depth, bias, valid, light_size, *, light_valid=True):
    light_valid = np.asarray(light_valid)
    if valid.ndim < 1 or pnt.shape != (*valid.shape, 3):
        raise ValueError('expected one world point per sample')
    if pnt.dtype != np.float32 or valid.dtype != np.bool_ or light_valid.dtype != np.bool_:
        raise TypeError('expected float32 points and boolean masks')
    if depth.ndim not in (3, 4) or not min(depth.shape[-2:]):
        raise ValueError('expected nonempty depth maps')
    spec = shadow_filter.FilterSpec(prod(valid.shape[1:]), *depth.shape[-3:])
    if light_matrix.ndim not in (3, 4) or light_matrix.shape[-3:] != (spec.lights, 4, 4):
        raise ValueError('expected one 4x4 matrix per light')
    lights = (valid.shape[0], spec.lights)
    shape = (*valid.shape, spec.lights)

    def broadcast(value, *tail):
        return np.broadcast_to(np.asarray(value, np.float32), (*lights, *tail))

    data = _Data(valid.shape[0], np.float32, pnt, broadcast(light_matrix, 4, 4),
                 broadcast(depth, spec.height, spec.width), broadcast(bias), valid, broadcast(light_size),
                 np.broadcast_to(light_valid, lights), np.empty(shape, np.int32), np.empty(shape, np.float32),
                 np.empty(shape, np.float32), np.empty(shape, bool))
    return spec, data


def _custom(cx, kind, dst, src, arg=None):
    cx.ops.append((kind, dst.ref(), src.ref(), arg))
    engine = {'finite': 'Scalar', 'gather': 'GpSimd'}.get(kind, 'Vector')
    cx.instructions[engine] += cx.G if kind == 'gather' else 1
    return dst


def _project(cx, model, light):
    work = _ray_prim._Work(cx)
    op = work.op
    fields = cx.fields

    def expand(value):
        return work.keep(_custom(cx, 'expand', cx.temp(model.samples, 1), value))

    matrix = fields['light_matrix'].rows(light, 1)
    bias = expand(fields['bias'].rows(light, 1))
    size = expand(fields['light_size'].rows(light, 1))
    mask = op('mul_rows', fields['valid'], fields['light_valid'].rows(light, 1))
    clip = []
    for axis in range(4):
        row = matrix.cols(4 * axis, 4)
        terms = [op('mul_rows', fields['pnt'].cols(index), row.cols(index)) for index in range(3)]
        clip.append(op('add', op('add', terms[0], terms[1]), op('add', terms[2], expand(row.cols(3)))))
    check = work.keep(cx.temp(model.samples, 1))
    for value in (bias, size, *clip):
        _custom(cx, 'finite', check, value)
        cx.issue('mul', mask, mask, check)
    divisor = clip.pop()
    zero = op('fill', divisor, 0.)
    cx.issue('mul', mask, mask, op('greater', divisor, zero))
    cx.issue('mul', mask, mask, op('ge', size, 0.))
    for coord in clip:
        _custom(cx, 'lte', check, op('abs', coord), divisor.ref())
        cx.issue('mul', mask, mask, check)
    safe = work.select(mask, divisor, 1.)
    scale = work.select(op('lt', safe, 2.**-126), op('fill', safe, 2.**24), 1.)
    inverse = work.keep(prim_recip.emit_recip(cx, op('mul', safe, scale), seed=_ray_prim._exact_seed, steps=0))
    col, row, receiver = [op('mul', op('mul', work.select(mask, coord, 0.), scale), inverse) for coord in clip]
    cx.issue('neg', row, row)
    for coord, extent in ((col, model.width), (row, model.height), (receiver, 1)):
        cx.issue('offset', coord, coord, 1.)
        cx.issue('scale', coord, coord, extent * .5)
    threshold = op('sub', receiver, work.select(mask, bias, 0.))
    outputs = row, col, receiver, threshold, size, mask
    work.finish(*outputs)
    return outputs


def _axis(cx, center, extent, grid, radius):
    positions = []
    rounded = cx.temp(*center.shape, nl.int32)
    for step in grid:
        if radius is None:
            position = cx.binary('offset', center, step)
        else:
            position = cx.binary('scale', radius, step)
            cx.issue('add', position, center, position)
        _custom(cx, 'clamp', position, position, float(extent - 1))
        cx.issue('copy', rounded, position)
        cx.issue('greater', position, rounded, position)
        cx.issue('sub', position, rounded, position)
        positions.append(position)
    cx.release(rounded)
    return positions


def _sample(cx, model, plane, row, col, threshold, radius=None):
    grid = (-1., 0., 1.) if radius is None else (-1., -.5, 0., .5, 1.)
    rows = _axis(cx, row, model.height, grid, radius)
    cols = _axis(cx, col, model.width, grid, radius)
    indices = cx.temp(model.samples, len(grid)**2, nl.uint32)
    for vertical, base in enumerate(rows):
        cx.issue('scale', base, base, float(model.width))
        for horizontal, offset in enumerate(cols):
            cx.issue('add', indices.cols(vertical * len(grid) + horizontal), base, offset)
    for tile in rows + cols:
        cx.release(tile)
    depths = _custom(cx, 'gather', cx.temp(*indices.shape), plane, indices.ref())
    cx.release(indices)
    bits = cx.binary('ge', depths, 0.)
    bounds = cx.binary('le', depths, 1.)
    cx.issue('mul', bits, bits, bounds)
    cx.release(bounds)
    check = cx.temp(model.samples, 1)
    for tap in range(depths.shape[1]):
        value = depths.cols(tap)
        if radius is None:
            cx.issue('greater', check, threshold, value)
        else:
            _custom(cx, 'lte', check, threshold, value.ref())
        cx.issue('mul', bits.cols(tap), bits.cols(tap), check)
    cx.release(check)
    count = cx.temp(model.samples, 1)
    cx.issue('sum_cols', count, bits)
    total = None
    if radius is None:
        selected = cx.select(bits, depths, 0.)
        total = cx.binary('copy', selected.cols(0))
        for tap in range(1, 9):
            cx.issue('add', total, total, selected.cols(tap))
        cx.release(selected)
    cx.release(depths)
    cx.release(bits)
    return count, total


def _radius(cx, count, total, receiver, size, limit):
    work = _ray_prim._Work(cx)
    op = work.op
    zero = op('fill', count, 0.)
    blocked = op('greater', count, zero)
    inv_count = work.keep(prim_recip.emit_recip(cx, work.select(blocked, count, 1.),
                                              seed=_ray_prim._exact_seed, steps=0))
    mean = op('mul', total, inv_count)
    gap = op('sub', receiver, mean)
    spread = op('mul', blocked, op('mul', op('greater', gap, zero), op('greater', size, zero)))
    positive = op('greater', mean, zero)
    numerator = op('mul', work.select(spread, size, 0.), gap)
    quotient = work.keep(prim_recip.emit_div(cx, numerator, work.select(positive, mean, 1.),
                                           seed=_ray_prim._exact_seed, steps=0))
    _custom(cx, 'clamp', quotient, quotient, limit)
    radius = work.select(spread, work.select(positive, quotient, limit), 0.)
    work.finish(blocked, radius)
    return blocked, radius


def emit(cx, model):
    fields = cx.fields
    for light in range(model.lights):
        projection = _project(cx, model, light)
        row, col, receiver, threshold, size, mask = projection
        plane = fields['depth'].rows(light, 1)
        count, total = _sample(cx, model, plane, row, col, threshold)
        cx.issue('mul', count, count, mask)
        blocked, radius = _radius(cx, count, total, receiver, size, float(max(model.height, model.width)))
        cx.issue('copy', fields['projected'].cols(light), mask)
        cx.issue('copy', fields['blocker_count'].cols(light), count)
        cx.issue('copy', fields['filter_radius'].cols(light), radius)
        for tile in (total, count, size, receiver):
            cx.release(tile)
        passed, _ = _sample(cx, model, plane, row, col, threshold, radius)
        cx.issue('scale', passed, passed, 1. / 25)
        visibility = cx.select(blocked, passed, mask)
        cx.issue('copy', fields['visibility'].cols(light), visibility)
        for tile in (row, col, threshold, mask, blocked, radius, passed, visibility):
            cx.release(tile)


def build(m: shadow_filter.FilterSpec, G=1, *, taps=False) -> _conv.Kernel:
    """The kernel for ``m``; with ``taps`` the taps form (``shadow_filter._Taps``): no map in on-chip memory."""
    if min(m) < 1:
        raise ValueError('physical tiles require nonempty dimensions')
    cx = _conv.Context(G)
    samples, lights, height, width = m
    sizes = ((samples, 3), (lights, 16), (lights, 1 if taps else height * width), (lights, 1), (samples, 1),
             (lights, 1), (lights, 1), *((samples, lights),) * 4)
    for name, size in zip(BINDING.reads + BINDING.writes, sizes, strict=True):
        dtype = nl.int32 if name in ('valid', 'light_valid', 'blocker_count', 'projected') else nl.float32
        cx.fields[name] = cx.temp(*size, dtype)
    cx.instructions['DMA'] = len(sizes)
    fetch = shadow_filter._Taps(cx, {'depth': height * width}) if taps else None
    emit(cx, m)
    ports = shadow_filter._Ports(BINDING, cx, fetch)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets, results = ports.targets, ports.results

    @nki.jit
    def kernel(pnt, light_matrix, depth, bias, valid, light_size, light_valid):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (pnt, light_matrix, depth, bias, valid, light_size, light_valid)
        for index, source in zip(targets, inputs, strict=True):
            nisa.dma_copy(dst=slots[index], src=source)
        shadow_filter._execute(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in results]
        for target, index in zip(outputs, results, strict=True):
            nisa.dma_copy(dst=target, src=slots[index])
        return tuple(outputs)

    inputs = tuple(np.int32 if name in ('valid', 'light_valid') else np.float32 for name in BINDING.reads)
    return ports.kernel(_conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                                     cx.slot_bytes, kernel, shapes[:7], inputs))


def soft_shadow(pnt, light_matrix, depth, bias, valid, light_size, *, light_valid=True):
    spec, data = bind(pnt, light_matrix, depth, bias, valid, light_size, light_valid=light_valid)
    if data.visibility.size:
        data = build(spec).simulate(data)
    return SoftShadow(*(getattr(data, name) for name in BINDING.writes))
