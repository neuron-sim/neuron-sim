"""Stream raster tiles through a shared per-geom descriptor and RGB atlas."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_render import _hw
from neuron_sim.runtime import conv as _conv
from neuron_sim.render.texture.texture_mip_sample import kernel as texture_mip_sample
from neuron_sim.render.texture.render_texture_step.static import BINDING, texture_resources

BLOCK = 128


def _atlas(model):
    resources = texture_resources(model)
    if not resources.textures:
        return ()
    descriptors = [(1, 1, -1)]
    images = []
    origin = 0
    for (image,) in resources.textures:
        height, width = image.shape[:2]
        descriptors.append((width, height, origin))
        images.append(image.ravel())
        origin += height * width
    table = np.asarray(descriptors, np.float32)[resources.geom_texture + 1]
    return table.ravel(), np.concatenate(images, dtype=np.float32) / 255


def emit(cx, model, constants):
    """Replace the resident RGB tile, leaving geom IDs and coordinates intact."""
    geom, uv, base = (cx.fields[name] for name in BINDING.reads)
    count = geom.shape[0]

    def issue(kind, dst, src, arg=None):
        operand = arg.ref() if isinstance(arg, _conv.Tile) else arg
        cx.ops.append((kind, dst.ref(), src.ref(), operand))
        engine = {'lookup': 'GpSimd', 'finite': 'Scalar'}.get(kind, 'Vector')
        cx.instructions[engine] += cx.G if kind == 'lookup' else 1

    def gather(table, index):
        address = cx.binary('scale', index, 3.)
        indices = cx.temp(count, 3, nl.uint32)
        for channel in range(3):
            cx.issue('offset', indices.cols(channel), address, float(channel))
        cx.release(address)
        values = cx.temp(count, 3)
        issue('lookup', values, table, indices)
        cx.release(indices)
        return values

    def axis(coord, extent):
        position = cx.binary('mul', coord, extent)
        cx.issue('offset', position, position, -.5)
        issue('clamp', position, position, float(max_extent - 1))
        limit = cx.binary('offset', extent, -1.)
        issue('minimum', position, position, limit)
        rounded = cx.temp(count, 1, nl.int32)
        cx.issue('copy', rounded, position)
        lower = cx.binary('greater', rounded, position)
        cx.issue('sub', lower, rounded, lower)
        cx.release(rounded)
        cx.issue('sub', position, position, lower)
        upper = cx.binary('offset', lower, 1.)
        issue('minimum', upper, upper, limit)
        cx.release(limit)
        return lower, upper, position

    def blend(first, second, weight):
        inverse = cx.binary('scale', weight, -1.)
        cx.issue('offset', inverse, inverse, 1.)
        issue('weight', first, first, inverse)
        issue('weight', second, second, weight)
        cx.issue('add', first, first, second)
        cx.release(inverse)
        cx.release(second)
        return first

    hit = cx.binary('ge', geom, 0.)
    inside = cx.binary('lt', geom, float(model.ngeom))
    cx.issue('mul', hit, hit, inside)
    cx.release(inside)
    result = cx.temp(count, 3)
    cx.issue('fill', result, result, 0.)
    for channel in range(3):
        cx.issue('copy_if', result.cols(channel), base.cols(channel), hit)
    cx.fields['raster_rgb'] = result
    if not constants:
        cx.release(hit)
        return

    table, pixels = constants
    max_extent = max(max(chain[0]) for chain in texture_resources(model).layout)
    safe = cx.temp(count, 1)
    issue('clamp', safe, geom, float(model.ngeom - 1))
    info = gather(table, safe)
    cx.release(safe)
    width, height, origin = (info.cols(index) for index in range(3))
    mapped = cx.binary('ge', origin, 0.)
    cx.issue('mul', hit, hit, mapped)
    cx.release(mapped)
    issue('clamp', origin, origin, float(pixels.shape[1] // 3 - 1))
    finite = cx.temp(count, 2)
    issue('finite', finite, uv)
    for component in range(2):
        cx.issue('mul', hit, hit, finite.cols(component))
    coords = cx.select(finite, uv, 0.)
    cx.release(finite)
    issue('clamp', coords, coords, 1.)
    left, right, du = axis(coords.cols(0), width)
    top, bottom, dv = axis(coords.cols(1), height)
    cx.release(coords)
    rows = []
    for row in (top, bottom):
        cx.issue('mul', row, row, width)
        cx.issue('add', row, row, origin)
        pair = []
        for column in (left, right):
            index = cx.binary('add', row, column)
            pair.append(gather(pixels, index))
            cx.release(index)
        rows.append(blend(*pair, du))
        cx.release(row)
    color = blend(*rows, dv)
    cx.issue('mul', color, color, base)
    for channel in range(3):
        cx.issue('copy_if', result.cols(channel), color.cols(channel), hit)
    for tile in (hit, info, left, right, du, dv, color):
        cx.release(tile)


def _build(model, group):
    height, width = _hw(model)
    size = model.ncam * height * width
    if not size:
        raise ValueError('render_texture_step requires a nonempty camera frame')
    cx = _conv.Context(group)
    atlas = _atlas(model)
    constants = tuple(cx.temp(1, array.size) for array in atlas)
    tables = tuple(np.broadcast_to(array, cx.shapes[index]).copy() for index, array in enumerate(atlas))
    blocks = []
    for start in range(0, size, BLOCK):
        count = min(BLOCK, size - start)
        inputs = (cx.temp(count, 1, nl.int32), cx.temp(count, 2), cx.temp(count, 3))
        cx.fields.update(zip(BINDING.reads, inputs, strict=True))
        offset = len(cx.ops)
        emit(cx, model, constants)
        output = cx.fields['raster_rgb']
        blocks.append((start, start + count, tuple(tile.slot for tile in inputs), output.slot, tuple(cx.ops[offset:])))
        for tile in (*inputs, output):
            cx.release(tile)
    cx.instructions['DMA'] = len(tables) + 4 * len(blocks)
    shapes, dtypes = tuple(cx.shapes), tuple(cx.dtypes)
    frames = tuple((128, group, size, channels) for channels in (1, 2, 3))

    @nki.jit
    def kernel(raster_geomid, raster_uv, raster_rgb):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(len(tables)):
            nisa.dma_copy(dst=slots[index], src=_conv.shared_constant(tables[index]))
        result = nl.ndarray(frames[2], nl.float32, buffer=nl.shared_hbm)
        sources = (raster_geomid, raster_uv, raster_rgb)
        for start, stop, targets, dest, ops in blocks:
            for index in range(3):
                nisa.dma_copy(dst=slots[targets[index]], src=sources[index][:, :, start:stop, :])
            texture_mip_sample._execute(slots, ops)
            nisa.dma_copy(dst=result[:, :, start:stop, :], src=slots[dest])
        return result

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, frames, (np.int32, np.float32, np.float32))


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def build_resident(model, G=1, *, dynamic=False):
    from neuron_sim.render.texture import render_texture_resident
    from neuron_sim.runtime.resident_plan import Plan, Stage

    if G != 1:
        raise ValueError('resident texture requires G=1')
    if dynamic:
        return render_texture_resident.from_raster(model)
    inputs = {name: name for name in BINDING.reads}
    outputs = {'raster_rgb': 'sampled'}
    return Plan(inputs, {'sampled': 'raster_rgb'}, (Stage('sample', build(model), inputs, outputs),), outputs)
