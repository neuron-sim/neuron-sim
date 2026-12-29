"""Two-sided homogeneous shadow rasterization on environment partitions."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.ray_extra.kernel import _Math
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('shadow_depth_pass', ('tri_vert', 'light_view', 'light_projection', 'near', 'far', 'valid',
                                       'light_valid'), ('depth', 'hit'))
TILE = 64


class ShadowDepth(NamedTuple):
    depth: np.ndarray
    valid: np.ndarray


def _finite(work, value):
    exponent = work.op('mask_bits', value, 0x7f800000)
    return work.op('le', exponent, float(np.finfo(np.float32).max))


def _setup(cx, light):
    """Transform all faces together. Return oriented edges and four interpolation planes."""
    work = _Math(cx)
    fields = cx.fields
    world = fields['tri_vert']
    count = world.shape[0]
    unit = work.const(world.cols(0), 1.)

    def expand(value):
        return work.op('mul_rows', unit, value)

    def transform(matrix, vertices, rows):
        mapped = [work.keep(cx.temp(count, len(rows))) for _ in vertices]
        for column, row in enumerate(rows):
            linear = work.keep(cx.temp(count, 3))
            for axis in range(3):
                cx.issue('mul_rows', linear.cols(axis), unit, matrix.cols(row * 4 + axis))
            offset = expand(matrix.cols(row * 4 + 3))
            for dst, vertex in zip(mapped, vertices, strict=True):
                product = work.keep(_math.emit_dot3(cx, linear, vertex))
                cx.issue('add', dst.cols(column), product, offset)
        return mapped

    view, projection, near, far, enabled = (fields[name].rows(light, 1) for name in
                                           ('light_view', 'light_projection', 'near', 'far', 'light_valid'))
    active = work.select(enabled, work.op('ge', near, 0.), 0.)
    active = work.all(active, work.op('greater', far, near), _finite(work, far))

    def sanitize(values):
        finite = _finite(work, values)
        all_finite = work.keep(cx.temp(values.shape[0], 1))
        cx.issue('min_cols', all_finite, finite)
        return work.select(finite, values, 0.), all_finite

    view, view_ok = sanitize(view)
    projection, projection_ok = sanitize(projection)
    world, world_ok = sanitize(world)
    enabled = expand(work.all(active, view_ok, projection_ok))
    active = work.select(fields['valid'], work.all(enabled, world_ok), 0.)
    local = transform(view, [world.cols(index, 3) for index in (0, 3, 6)], range(3))
    clip = transform(projection, local, (0, 1, 3, 2))
    edges = [work.keep(_math.emit_cross(cx, clip[(index + 1) % 3], clip[(index + 2) % 3])) for index in range(3)]
    det = work.keep(_math.emit_dot3(cx, clip[0], edges[0]))
    active = work.all(active, _finite(work, det), work.op('greater', work.op('abs', det), work.const(det, 0.)))
    orientation = work.select(work.op('lt', det, 0.), work.const(det, -1.), 1.)
    for edge in edges:
        for axis in range(3):
            cx.issue('mul', edge.cols(axis), edge.cols(axis), orientation)
    distances = [work.op('neg', vertex.cols(2)) for vertex in local]
    lower, upper = expand(near), expand(far)
    planes = [[work.op('sub', distance, lower) for distance in distances],
              [work.op('sub', upper, distance) for distance in distances],
              [vertex.cols(2) for vertex in clip], [vertex.cols(3) for vertex in clip]]
    keep = [active, *edges, *clip, *planes[0], *planes[1]]
    work.finish(*keep)
    return active, edges, planes, keep


def _sample(cx, pixels, face, active, edges, planes, closest):
    work = _Math(cx)
    ones = work.const(closest, 1.)

    def product(values, scalar):
        return work.op('mul_rows', values, scalar.rows(face, 1))

    covered = product(ones, active)
    weights = []
    for edge in edges:
        terms = [product(coord, edge.cols(axis)) for axis, coord in enumerate((pixels.cols(0), pixels.cols(1), ones))]
        weight = work.op('add', work.op('add', terms[0], terms[1]), terms[2])
        weights.append(weight)
        covered = work.all(covered, work.op('ge', weight, 0.))

    def interpolate(plane):
        terms = [product(weight, value) for weight, value in zip(weights, plane, strict=True)]
        return work.op('add', work.op('add', terms[0], terms[1]), terms[2])

    lower, upper, divisor, numerator = map(interpolate, planes)
    magnitude = work.op('abs', numerator)
    margin = work.op('sub', divisor, magnitude)
    covered = work.all(covered, work.op('ge', lower, 0.), work.op('ge', upper, 0.),
                       work.op('greater', divisor, work.const(divisor, 0.)), _finite(work, divisor),
                       _finite(work, numerator), work.op('ge', margin, 0.))
    safe = work.select(covered, divisor, 1.)
    ndc = work.keep(emit_div(cx, work.select(covered, numerator, 0.), safe))
    depth = work.op('scale', work.op('offset', ndc, 1.), .5)
    boundary = work.op('le', margin, 0.)
    depth = work.select(boundary, work.op('ge', numerator, 0.), depth)
    nearer = work.all(covered, work.op('greater', closest, depth))
    cx.issue('copy_if', closest, depth, nearer)
    work.finish()


def emit(cx, model, constants):
    nlight, size = model
    pixels, = constants
    _raster(cx, nlight, size, [(start, min(TILE, size - start), pixels.rows(start, min(TILE, size - start)))
                               for start in range(0, size, TILE)])


def _raster(cx, nlight, size, tiles):
    """Rasterize every light into its ``size`` texels of ``depth`` and ``hit``; ``tiles`` lists ``(start, length,
    pixels)`` per tile of texels, ``pixels`` the tile's (length, 2) centers (or a callable that emits them)."""
    for light in range(nlight):
        active, edges, planes, keep = _setup(cx, light)
        for start, length, pixels in tiles:
            offset = light * size + start
            closest = cx.fields['depth'].rows(offset, length)
            cx.issue('fill', closest, closest, 2.)
            centers = pixels() if callable(pixels) else pixels
            for face in range(active.shape[0]):
                _sample(cx, centers, face, active, edges, planes, closest)
            if centers is not pixels:
                cx.release(centers)
            hit = cx.binary('lt', closest, 2.)
            cx.issue('copy', cx.fields['hit'].rows(offset, length), hit)
            depth = cx.select(hit, closest, 1.)
            cx.issue('copy', closest, depth)
            cx.release(depth)
            cx.release(hit)
        for tile in keep:
            cx.release(tile)


@dataclass
class ShadowKernel(_conv.Kernel):
    dimensions: tuple = ()

    def batches(self, tri_vert, light_view, light_projection, near, far, valid, *, light_valid=True):
        ntri, nlight, _, _ = self.dimensions
        nenv = len(tri_vert)
        if tri_vert.shape != (nenv, ntri, 3, 3) or tri_vert.dtype != np.float32:
            raise ValueError('expected float32 (E,T,3,3) triangles matching build')
        if np.asarray(valid).dtype != np.bool_ or np.asarray(light_valid).dtype != np.bool_:
            raise TypeError('expected boolean participation bits')
        lights = (nenv, nlight)
        matrices = (*lights, 4, 4)
        valid = np.broadcast_to(valid, (nenv, ntri))
        if not ntri:
            tri_vert = np.zeros((nenv, 1, 3, 3), np.float32)
            valid = np.zeros((nenv, 1), bool)
        data = SimpleNamespace(nenv=nenv, tri_vert=tri_vert, valid=valid,
                               light_view=np.broadcast_to(light_view, matrices),
                               light_projection=np.broadcast_to(light_projection, matrices),
                               near=np.broadcast_to(near, lights), far=np.broadcast_to(far, lights),
                               light_valid=np.broadcast_to(light_valid, lights))
        return super().batches(data)

    def simulate(self, tri_vert, *args, **kwargs):
        shape = (len(tri_vert), *self.dimensions[1:])
        result = ShadowDepth(np.empty(shape, np.float32), np.empty(shape, bool))
        width = 128 * self.G
        for batch, inputs in enumerate(self.batches(tri_vert, *args, **kwargs)):
            start = batch * width
            for dst, src in zip(result, self.simulate_batch(*inputs), strict=True):
                dst[start:start + width] = src.reshape(width, *shape[1:])[:len(tri_vert) - start]
        return result


def build(ntri, nlight, height, width, G=1, *, rows=None):
    """Specialize map and scene extents only; all geometry and lights remain runtime inputs.

    With ``rows`` the kernel renders a band of ``rows`` map rows per partition (:func:`_band`): the map is split
    over partitions, so maps larger than one partition render band by band.
    """
    if ntri < 0 or min(nlight, height, width) < 1:
        raise ValueError('invalid scene dimensions')
    if rows is not None:
        return _band(ntri, nlight, height, width, G, rows)
    size = height * width
    cx = _conv.Context(G)
    rows = max(1, ntri)
    layouts = ((rows, 9), (nlight, 16), (nlight, 16), (nlight, 1), (nlight, 1), (rows, 1), (nlight, 1),
               (nlight * size, 1), (nlight * size, 1))
    for name, shape in zip((*BINDING.reads, *BINDING.writes), layouts, strict=True):
        dtype = nl.int32 if name in ('valid', 'light_valid', 'hit') else nl.float32
        cx.fields[name] = cx.temp(*shape, dtype)
    pixels = cx.temp(size, 2)
    centers = np.array([((2 * col + 1 - width) / width, (height - 1 - 2 * row) / height)
                        for row in range(height) for col in range(width)], np.float32)
    table = np.broadcast_to(centers, (128, G, size, 2)).astype(np.float32, order='C')
    emit(cx, (nlight, size), (pixels,))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    pixel_slot = pixels.slot
    cx.instructions['DMA'] = len(layouts) + 1

    @nki.jit
    def raster(world, view, projection, near, far, valid, enabled):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((world, view, projection, near, far, valid, enabled)):
            nisa.dma_copy(dst=slots[index], src=field)
        nisa.dma_copy(dst=slots[pixel_slot], src=_conv.shared_constant(table))
        _conv.execute_ops(slots, ops)
        results = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=results[index], src=slots[slot])
        return results[0], results[1]

    return ShadowKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, raster,
                        shapes[:7], (np.float32,) * 5 + (np.int32,) * 2, dimensions=(ntri, nlight, height, width))


# reads of the band form: the map form's and the band's row centers
BAND_READS = (*BINDING.reads, 'band_y')


def centers(height, width):
    """Texel centers of a ``height`` x ``width`` map as the kernel holds them: x per column, y per row (float32)."""
    cols = np.array([(2 * col + 1 - width) / width for col in range(width)], np.float32)
    lines = np.array([(height - 1 - 2 * row) / height for row in range(height)], np.float32)
    return cols, lines


def _band(ntri, nlight, height, width, G, rows):
    """The band form: each partition renders ``rows`` map rows of its lights, whose texel-center y it reads from the
    input ``band_y`` (rows,); the x of the ``width`` columns is a constant. ``depth`` holds the band's
    ``rows * width`` texels per light, row-major, 1 where no triangle covers a texel; it is the only output (the
    kernel's ``output_names``: ``hit`` is ``depth < 1`` and stays on chip, half the bytes a launch returns). The
    coverage, depth and ordering of every texel are those of the map form: the same center coordinates
    (:func:`centers`) and the same per-texel operations, on tiles of at most :data:`TILE` texels within one
    row."""
    if type(rows) is not int or not 0 < rows <= height:
        raise ValueError(f'rows must be an integer in [1, {height}], not {rows!r}')
    size = rows * width
    cx = _conv.Context(G)
    count = max(1, ntri)
    layouts = ((count, 9), (nlight, 16), (nlight, 16), (nlight, 1), (nlight, 1), (count, 1), (nlight, 1),
               (rows, 1), (nlight * size, 1), (nlight * size, 1))
    for name, shape in zip((*BAND_READS, *BINDING.writes), layouts, strict=True):
        dtype = nl.int32 if name in ('valid', 'light_valid', 'hit') else nl.float32
        cx.fields[name] = cx.temp(*shape, dtype)
    columns = cx.temp(width, 1)
    table = np.broadcast_to(centers(height, width)[0][:, None], (128, G, width, 1)).astype(np.float32, order='C')
    band_y = cx.fields['band_y']

    def tile(row, start, length):
        def pixels():
            values = cx.temp(length, 2)
            cx.issue('copy', values.cols(0), columns.rows(start, length))
            cx.issue('fill', values.cols(1), values.cols(1), 1.)
            cx.issue('mul_rows', values.cols(1), values.cols(1), band_y.rows(row, 1))
            return values
        return row * width + start, length, pixels

    _raster(cx, nlight, size, [tile(row, start, min(TILE, width - start)) for row in range(rows)
                               for start in range(0, width, TILE)])
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    depth_slot = cx.fields['depth'].slot
    column_slot = columns.slot
    cx.instructions['DMA'] = len(layouts)

    @nki.jit
    def raster(world, view, projection, near, far, valid, enabled, band_y):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((world, view, projection, near, far, valid, enabled, band_y)):
            nisa.dma_copy(dst=slots[index], src=field)
        nisa.dma_copy(dst=slots[column_slot], src=_conv.shared_constant(table))
        _conv.execute_ops(slots, ops)
        depth = nl.ndarray(shapes[depth_slot], dtype=dtypes[depth_slot], buffer=nl.shared_hbm)
        nisa.dma_copy(dst=depth, src=slots[depth_slot])
        return depth

    kernel = _conv.Kernel(BINDING.segment, BAND_READS, BINDING.writes, G, cx.instructions, cx.slot_bytes, raster,
                          shapes[:8], (np.float32,) * 5 + (np.int32,) * 2 + (np.float32,), output_names=('depth',))
    kernel.band = (rows, height, width)
    return kernel
