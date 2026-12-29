"""Pixel-parallel raster consumer of resident, camera-space raster buckets."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.flags import counter_index
from neuron_sim.runtime.layout_render import BIN_CAPACITY, FLAG_BITS, _hw
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.ray_extra import kernel as _ray_extra
from neuron_sim.primitives.ray_prim import kernel as _ray_prim
from neuron_sim.render.core.ray import kernel as ray
from neuron_sim.render.core.raster_setup import kernel as setup
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.render.core.raster.static import BINDING as BINDING
from neuron_sim.render.core.raster.static import candidates, check_supported, pixels
from neuron_sim.render.core.render_mesh import make_render_mesh
from neuron_sim.types import GeomType


def _curve(cx, model, fields, world, kind, ids, depth, winner, normal, branch=False):
    work = _ray_extra._Math(cx)
    ids = [int(index) for index in ids]
    if branch:
        # With ``branch`` (the raster's pixel stage) the batch is a run-time branch, skipped when no ray of the
        # tile passes within a geom's bounding sphere (geom_rbound), which is most tiles: a curved geom covers
        # few of them. The test only skips: (delta.d)^2 >= (|delta|^2 - r^2)|d|^2 with a margin of 1.1 r^2 and
        # 2^-16 |delta|^2, far above the rounding of these products, and no test of the ray's direction.
        flag = work.keep(cx.temp(1, 1, nl.int32))
        lanes = work.keep(cx.temp(1, len(ids)))
        near = work.keep(cx.temp(1, len(ids)))
        axes = [world.cols(axis) for axis in range(3)]
        squared = work.dot(axes, axes)
        for col, geom in enumerate(ids):
            item = _ray_extra._Math(cx)
            delta = item.op('sub', fields['cam_xpos'], fields['geom_xpos'].rows(geom, 1))
            parts = [delta.cols(axis) for axis in range(3)]
            along = item.dot(parts, axes)
            reach = item.op('mul', along, along)
            radius = float(model.geom_rbound[geom])
            distance = item.op('offset', item.op('scale', item.dot(parts, parts), 1 - 2**-16), -1.1 * radius**2)
            limit = item.op('mul', distance, squared)
            cx.issue('copy', near.cols(col), item.op('le', item.op('greater', limit, reach), 0.))
            item.finish()
        start, counts = len(cx.ops), dict(cx.instructions)
    origin, direction = ray._local(work, ids, fields['geom_xpos'], fields['geom_xmat'], fields['cam_xpos'], world)
    shift = ray._shift(work, origin, direction, model.geom_rbound[ids])
    module = _ray_extra if kind == GeomType.CYLINDER else _ray_prim
    hit, root = getattr(module, 'emit_ray_' + kind.name.lower() + '_hit')(cx, origin, direction, model.geom_size[ids])
    work.keep(hit)
    work.keep(root)
    axial = work.op('add', root, shift)
    for col, geom in enumerate(ids):
        item = _ray_extra._Math(cx)
        value = axial.cols(col)
        smaller = item.op('greater', depth, value)
        equal_or_less = item.op('le', item.op('greater', value, depth), 0.)
        tie = item.all(equal_or_less, item.op('ge', winner, int(geom) + 1))
        choose = item.all(hit.cols(col), item.select(item.op('ge', winner, 0), item.alu('max', smaller, tie), 1.))
        point = item.keep(cx.temp(1, 3))
        for axis in range(3):
            part = item.at(origin.rows(axis, 1).cols(col), direction.rows(axis, 1).cols(col), root.cols(col))
            cx.issue('copy', point.cols(axis), part)
        size = model.geom_size[geom]
        if kind == GeomType.ELLIPSOID:
            for axis in range(3):
                cx.issue('scale', point.cols(axis), point.cols(axis), float(1 / size[axis]**2))
        elif kind in (GeomType.CAPSULE, GeomType.CYLINDER):
            height = point.cols(2)
            if kind == GeomType.CAPSULE:
                clamped = item.alu('min', item.alu('max', height, item.const(height, -size[1])),
                                   item.const(height, size[1]))
                cx.issue('sub', height, height, clamped)
            else:
                velocity = direction.rows(2, 1).cols(col)
                moving = item.moving(velocity)
                inverse = item.recip(item.select(moving, velocity, 1.))
                cap = item.const(height, 0.)
                for sign in (-1, 1):
                    numerator = item.op('sub', item.const(height, sign * size[1]), origin.rows(2, 1).cols(col))
                    delta = item.op('sub', root.cols(col), item.op('mul', numerator, inverse))
                    same = item.all(moving, item.op('le', item.op('abs', delta), 0.))
                    cx.issue('copy_if', cap, item.const(height, sign), same)
                for axis in range(2):
                    cx.issue('copy_if', point.cols(axis), item.const(height, 0.), item.op('abs', cap))
                cx.issue('copy', height, cap)
        unit, length = emit_normalize3(cx, point)
        face = _math.emit_mat_vec(cx, fields['geom_xmat'].rows(int(geom), 1), unit)
        for axis in range(3):
            cx.issue('copy_if', normal.cols(axis), face.cols(axis), choose)
        cx.issue('copy_if', depth, value, choose)
        cx.issue('copy_if', winner, item.const(value, geom), choose)
        for tile in (unit, length, face):
            cx.release(tile)
        item.finish()
    if branch:
        _when(cx, start, counts, flag, near, lanes)
    work.finish()


def _when(cx, start, counts, flag, source, lanes=None):
    """Make the instructions emitted since ``start`` a run-time branch, taken when ``source`` has a nonzero
    element: one partition of it (``source`` is the same on every partition), or with ``lanes`` (a tile of
    ``source``'s width) any partition. The instruction counts keep the body, which bounds the work; what it
    added is also kept in ``cx.branched``, the work a tile skips when the branch is not taken."""
    branched = cx.__dict__.setdefault('branched', {})
    for engine, value in cx.instructions.items():
        branched[engine] = branched.get(engine, 0) + value - counts.get(engine, 0)
    body = tuple(cx.ops[start:])
    if lanes is None:
        cx.ops[start:] = [('when', flag.ref(), source.ref(), body)]
    else:
        cx.ops[start:] = [('when_any', flag.ref(), (source.ref(), lanes.ref()), body)]
        cx.instructions['GpSimd'] += 1
    cx.instructions['Vector'] += 1


def _outer(cx, left, right, count):
    dst = cx.temp(1, count)
    cx.ops.append(('outer', dst.ref(), left.ref(), right.ref()))
    cx.instructions['Tensor'] += cx.G
    cx.instructions['Vector'] += cx.G
    return dst


def _batch(cx, coef, ranks, xy, ones, best, winner):
    width = coef.shape[0]
    work = _ray_extra._Math(cx)
    valid = work.op('ge', ranks, 0.)
    for row in range(4):
        edge = _ray_extra._Math(cx)
        products = [edge.keep(_outer(cx, ones, coef.cols(3 * row + axis), width)) for axis in range(3)]
        for axis, factor in enumerate(xy):
            product = products[axis]
            cx.ops.append(('scale_tile', product.ref(), product.ref(), factor.ref()))
            cx.instructions['Vector'] += 1
        value = edge.op('sub', edge.op('add', *products[:2]), products[2])
        if row < 3:
            cx.issue('mul', valid, valid, edge.op('ge', value, 0.))
            edge.finish()
        else:
            edge.finish(value)
            work.keep(value)
    inverse = work.select(valid, value, 0.)
    def minimum(value):
        reduced = work.keep(cx.temp(1, 1))
        cx.issue('min_cols', reduced, value)
        return reduced

    nearest = work.op('neg', minimum(work.op('neg', inverse)))
    spread = work.keep(cx.temp(1, width))
    cx.ops.append(('spread', spread.ref(), nearest.ref(), None))
    cx.instructions['Vector'] += 1
    same = work.op('le', work.op('greater', spread, inverse), 0.)
    rank = minimum(work.select(work.all(same, valid), ranks, float(2**24)))
    choose = work.all(work.op('greater', nearest, work.const(nearest, 0.)),
                      work.alu('max', work.op('greater', nearest, best), work.all(
                          work.op('greater', winner, rank), work.op('le', work.op('greater', best, nearest), 0.))))
    cx.issue('copy_if', best, nearest, choose)
    cx.issue('copy_if', winner, rank, choose)
    work.finish()


def _flat_ranks(rank, flat):
    """Ranks counted among the flat primitives only: the same order, so the same ties, with no gaps.

    Ranks order only flat candidates against each other (curved geoms are drawn by ray, ties by geom id), so
    numbering the flat ones 0..n-1 keeps every comparison and makes the normal table one row per flat primitive.
    """
    flat = np.asarray(flat, bool)
    sorted_flat = np.zeros(len(rank), np.int64)
    sorted_flat[rank] = flat
    before = np.cumsum(sorted_flat) - sorted_flat
    return before[rank].astype(np.int32)


def _normal_constant(mesh, runs):
    """[128, 1, 1, 256 + 4 * chunks] constant of the normal lookup, or None without flat primitives.

    Columns: an identity and an all-ones 128 x 128 block, then per chunk of 128 flat ranks the rank each
    partition stands for (128 * chunk + partition), then per chunk the three local normal components of the
    primitive with that rank (zero past the last one). Partition k of chunk c holds rank 128 * c + k.
    """
    count = sum(stop - first for first, stop, _, _ in runs)
    if not count:
        return None
    chunks = (count + 127) // 128
    table = np.zeros((chunks * 128, 3), np.float32)
    for first, stop, _, start_rank in runs:
        for prim in range(first, stop):
            table[start_rank + prim - first] = (0., 0., 1.) if prim >= mesh.ntri else mesh.tri_normal[prim]
    lanes = np.arange(128, dtype=np.float32)
    ranks = lanes[:, None] + 128 * np.arange(chunks, dtype=np.float32)
    normals = table.reshape(chunks, 128, 3).transpose(1, 0, 2).reshape(128, -1)
    value = np.concatenate((np.eye(128, dtype=np.float32), np.ones((128, 128), np.float32), ranks, normals), axis=1)
    return value.reshape(128, 1, 1, -1)


def _normal_lookup(cx, fields, rank):
    """Local normal of each pixel's winning flat rank, as one-hot matrix products on the Tensor engine.

    Per frame: the rank column times the identity is a diagonal matrix; the all-ones matrix times it spreads
    the 128 pixel ranks to every partition; comparing that with the rank each partition stands for gives the
    transposed one-hot of a chunk of 128 ranks, and its product with the chunk's normal rows sums, for every
    pixel, the one row of its rank. A pixel whose rank is in no chunk (no flat hit) gets zero.
    """
    table, diagonal, hot = fields['normal_lookup']
    chunks = (table.shape[1] - 256) // 4
    local = cx.temp(1, 3)
    cx.ops.append(('normal_lookup', local.ref(), rank.ref(), (table.slot, diagonal.slot, hot.slot, chunks)))
    cx.instructions['Vector'] += cx.G * (2 + chunks)
    cx.instructions['Tensor'] += cx.G * (1 + chunks)
    return local


def _flat_runs(model):
    """The render mesh and its runs of flat primitives, ranked among the flat primitives only."""
    mesh = make_render_mesh(model)
    _, rank, flat, _ = candidates(model)
    geom = np.concatenate((mesh.tri_geom, mesh.plane_geom))
    return mesh, tuple(_runs(flat, geom, _flat_ranks(rank, flat)))


def _runs(flat, geom, rank):
    first = 0
    while first < len(flat):
        stop = first + 1
        while stop < len(flat) and geom[stop] == geom[first] and rank[stop] == rank[first] + stop - first:
            stop += 1
        if flat[first]:
            yield first, stop, int(geom[first]), int(rank[first])
        first = stop


def _pixel_tile(cx, model, fields, segment, offset, constants):
    mesh, runs, curves, total = constants
    index = segment.start + offset
    ids, coef, overflow = (array[offset] for array in (segment.indices, segment.coefficients, segment.overflow))
    cx.ops.append(('diagnose', (fields['flags'].slot, fields['overflow_count'].slot), overflow.slot, None))
    cx.instructions['GpSimd'] += 3
    work = _ray_extra._Math(cx)
    pixel = fields['pixel'].rows(index, 1)
    ones = fields['ones']
    best = work.const(pixel.cols(0), 0.)
    rank = work.const(best, 2**24)
    if runs:
        xy = tuple(work.keep(cx.temp(1, 1)) for _ in range(2))
        for axis, factor in enumerate(xy):
            cx.ops.append(('pixel_axis', factor.slot, fields['xy'].slot, 2 * index + axis))
            cx.instructions['Tensor'] += 1
            cx.instructions['Vector'] += cx.G
        count = min(total, BIN_CAPACITY)
        raw = work.keep(_outer(cx, ones, ids.rows(0, count), count))
        ranks = work.const(raw, -1)
        for first, stop, _, start_rank in runs:
            item = _ray_extra._Math(cx)
            valid = item.all(item.op('ge', raw, first), item.op('lt', raw, stop))
            cx.issue('copy_if', ranks, item.op('offset', raw, float(start_rank - first)), valid)
            item.finish()
        _batch(cx, coef.rows(0, count), ranks, xy, ones, best, rank)
        if total > BIN_CAPACITY:
            replay = work.keep(_outer(cx, ones, overflow, 1))
            # The replay draws every flat primitive again and changes only frames whose bucket overflowed, so
            # it runs as a run-time branch, taken when one of the tile's frames overflowed (rarely). The
            # instruction counts keep it: they bound the work.
            flag = work.keep(cx.temp(1, 1, nl.int32))
            body, counts = len(cx.ops), dict(cx.instructions)
            for first, stop, geom, start_rank in runs:
                for start in range(first, stop, BIN_CAPACITY):
                    size = min(stop - start, BIN_CAPACITY)
                    geoms = [geom] * size
                    if start >= mesh.ntri:
                        camera, valid = setup._planes(cx, fields, 0, geoms)
                    else:
                        packets = [(part, mesh.tri_vert[start+part:start+min(size, part+56)].reshape(1, -1).copy())
                                   for part in range(0, size, 56)]
                        vertices = setup._vertices(cx, fields, geoms, packets)
                        camera, valid = setup.emit_coefficients(cx, vertices)
                        cx.release(vertices)
                    packet = _ray_extra._Math(cx)
                    mask = packet.keep(_outer(cx, ones, valid, size))
                    keys = packet.keep(cx.temp(1, size))
                    cx.ops.append(('static_ranks', keys.slot, start_rank + start - first, size))
                    cx.instructions['Vector'] += cx.G
                    gate = packet.keep(cx.temp(1, size))
                    cx.ops.append(('spread', gate.ref(), replay.ref(), None))
                    cx.instructions['Vector'] += 1
                    mapped = packet.select(packet.all(mask, packet.op('ge', gate, 1.)), keys, -1.)
                    _batch(cx, camera, mapped, xy, ones, best, rank)
                    packet.finish()
                    cx.release(camera)
                    cx.release(valid)
            _when(cx, body, counts, flag, replay)
    hit = work.op('lt', rank, 2**24)
    depth = work.select(hit, work.op('recip_exact', work.select(hit, best, 1.)), -1.)
    winner = work.const(depth, -1)
    normal = work.const(pixel, 0.)
    if runs and 'normal_lookup' in fields:
        # The winning rank picks its local normal by a one-hot product, and its geom's rotation by one masked
        # copy per run: the work no longer grows with the number of flat primitives.
        local = work.keep(_normal_lookup(cx, fields, rank))
        rot = work.const(fields['geom_xmat'].rows(0, 1), 0.)
        for first, stop, geom, start_rank in runs:
            attrib = _ray_extra._Math(cx)
            selected = attrib.all(attrib.op('ge', rank, start_rank), attrib.op('lt', rank, start_rank+stop-first))
            cx.issue('copy_if', winner, attrib.const(rank, geom), selected)
            spread = attrib.keep(cx.temp(1, 9))
            cx.ops.append(('spread', spread.ref(), selected.ref(), None))
            cx.instructions['Vector'] += 1
            cx.issue('copy_if', rot, fields['geom_xmat'].rows(geom, 1), spread)
            attrib.finish()
        face = work.keep(_math.emit_mat_vec(cx, rot, local))
        cx.issue('copy', normal, face)
        runs = ()
    for first, stop, geom, start_rank in runs:
        rot = fields['geom_xmat'].rows(geom, 1)
        attrib = _ray_extra._Math(cx)
        selected = attrib.all(attrib.op('ge', rank, start_rank), attrib.op('lt', rank, start_rank+stop-first))
        cx.issue('copy_if', winner, attrib.const(rank, geom), selected)
        for prim in range(first, stop):
            item = _ray_extra._Math(cx)
            matched = item.op('le', item.op('abs', item.op('offset', rank, float(first-start_rank-prim))), 0.)
            local = (0., 0., 1.) if prim >= mesh.ntri else mesh.tri_normal[prim]
            unit = item.keep(cx.temp(1, 3))
            for axis in range(3):
                cx.issue('fill', unit.cols(axis), unit.cols(axis), float(local[axis]))
            face = item.keep(_math.emit_mat_vec(cx, rot, unit))
            for axis in range(3):
                cx.issue('copy_if', normal.cols(axis), face.cols(axis), matched)
            item.finish()
        attrib.finish()
    world = work.keep(_math.emit_mat_vec(cx, fields['cam_xmat'], pixel))
    for kind, group in curves:
        for start in range(0, len(group), 8):
            _curve(cx, model, fields, world, kind, group[start:start+8], depth, winner, normal, branch=True)
    light = work.op('neg', fields['light']) if model.nlight else work.keep(cx.temp(1, 3))
    if not model.nlight:
        for axis in range(3):
            cx.issue('copy', light.cols(axis), fields['cam_xmat'].cols(axis*3+2))
    product = work.keep(_math.emit_dot3(cx, normal, light))
    shade = work.op('offset', work.op('scale', work.alu('max', product, work.const(product, 0.)), .7), .3)
    rgb = work.const(pixel, 0.)
    for geom in range(model.ngeom):
        item = _ray_extra._Math(cx)
        matches = item.op('le', item.op('abs', item.op('offset', winner, float(-geom))), 0.)
        for axis in range(3):
            cx.issue('copy_if', rgb.cols(axis), item.op('scale', shade, float(model.geom_rgba[geom, axis])), matches)
        item.finish()
    cx.ops.append(('write_tile', (depth.slot, winner.slot, rgb.slot, normal.slot), index, None))
    cx.instructions['DMA'] += 4
    work.finish()


def emit(cx, model, fields, *, frame_fields=None, pack=1, segment_size=6, buckets_only=False):
    """Consume original coefficients before the setup emitter localizes its borrowed slots."""
    mesh, runs = _flat_runs(model)
    _, _, flat, curves = candidates(model)
    # Buckets hold only the primitives the pixel stage draws (raster_setup.static.drawn_primitives).
    constants = mesh, runs, curves, int(flat.sum())

    def consumer(context, segment):
        context.ops.append(('pixels', None, None, None))
        context.G *= pack
        for offset in range(segment.count):
            if buckets_only:
                refs = tuple(items[offset].slot for items in (segment.indices, segment.overflow, segment.coefficients))
                context.ops.append(('bucket', refs, segment.start + offset, None))
                context.instructions['DMA'] += 4
                context.instructions['Vector'] += 1
            else:
                _pixel_tile(context, model, fields, segment, offset, constants)
        context.G //= pack
        context.ops.append(('frames', None, None, None))

    setup.emit(cx, model, fields if frame_fields is None else frame_fields, lambda *_: None,
               consume_camera=consumer, max_segment=segment_size)


class _RasterKernel(_conv.Kernel):
    """Pack a camera across frames; write back only valid pixels and real environments."""
    def camera_tables(self, cam):
        tile_rays = self.directions[cam]
        values = (self.coordinates[cam], tile_rays.transpose(1, 0, 2)[:, None],
                  tile_rays[:, :, :2].transpose(0, 2, 1), np.ones(128, np.float32))
        return tuple(np.broadcast_to(value.reshape(shape[0], 1, *shape[2:]), shape).astype(np.float32, order='C')
                     for value, shape in zip(values, self.shapes[4:8], strict=True))

    def _args(self, data, env, cam, flags, counts):
        packed = (data.geom_xpos[env], data.geom_xmat[env], data.cam_xpos[env, cam], data.cam_xmat[env, cam],
                  *self.camera_tables(cam),
                  data.light_xdir[env, :1] if self.model.nlight else np.zeros((self.frames, 1, 3), np.float32),
                  flags[env], counts[env, self.counter])
        args = []
        for idx, (value, shape, dtype) in enumerate(zip(packed, self.shapes, self.dtypes, strict=True)):
            if 4 <= idx <= 7:
                args.append(value)
                continue
            elif idx < 2 and not self.model.ngeom:
                source = np.zeros(shape, dtype)
            else:
                source = value.reshape(1, self.frames, *shape[2:])
            args.append(np.ascontiguousarray(np.broadcast_to(source, shape), dtype=dtype))
        return tuple(args)

    def _groups(self, data):
        for start in range(0, data.nenv, self.frames):
            env = np.arange(start, start + self.frames)
            env[env >= data.nenv] = 0
            yield start, env

    def batches(self, data):
        for _, env in self._groups(data):
            for cam in range(self.model.ncam):
                yield self._args(data, env, cam, data.flags, data.overflow_count)

    def render(self, data, launch):
        if data.dtype != np.float32:
            raise TypeError('raster requires float32 Data')
        images = [np.empty_like(getattr(data, name)) for name in self.writes[:4]]
        flags, counts = data.flags.copy(), data.overflow_count.copy()
        for start, env in self._groups(data):
            live = min(self.frames, data.nenv - start)
            for cam in range(self.model.ncam):
                result = launch(*self._args(data, env, cam, flags, counts))
                for dst, src in zip(images, result[:4], strict=True):
                    frame = dst[start:start+live, cam].reshape(live, -1, src.shape[-1])
                    tiles = src[:, :live].transpose(1, 2, 0, 3)
                    frame[:, self.tiles.indices[self.tiles.valid]] = tiles[:, self.tiles.valid]
                flags[start:start+live] = result[4].reshape(-1)[:live]
                counts[start:start+live, self.counter] = result[5].reshape(-1)[:live]
        return data.replace(**dict(zip(self.writes, (*images, flags, counts), strict=True)))

    def simulate(self, data):
        return self.render(data, self.simulate_batch)


def build(m, G=1):
    def plan():
        for pack in ((8, 4, 2, 1) if G == 1 else (1,)):
            for segment in ((4, 2, 1) if max(_hw(m)) >= 64 else (6, 3, 1)):
                try:
                    return _build(m.cast(np.float32), G, pack, segment)
                except _conv.CapacityError:
                    if pack == segment == 1:
                        raise
    return m.cache((__name__, G), plan)


def build_resident(model, counters, rows=128, split=False):
    """The resident raster of a 128-row batch whose first ``rows`` rows are environments (``split``: in launches
    that each stay inside the runtime's execution limit, ``raster_device.build``)."""
    from neuron_sim.render.core import raster_device as _raster_device

    return _raster_device.build(model, build(model), counters, rows, split)


def sbuf_bytes(m):
    return build(m).sbuf_peak


def _flat_ops(ops):
    """The instructions of ``ops`` with each run-time branch's body in place of the branch."""
    for instruction in ops:
        if instruction[0] in ('when', 'when_any'):
            yield from _flat_ops(instruction[3])
        else:
            yield instruction


def _windows(image, inputs, count, total):
    frames = inputs[0][1]

    @nki.jit
    def stream(positions, rotations, eye, camera, coordinates, pixel, xy, ones, light, flags, overflow_count):
        images = [nl.ndarray((128, frames, total, channels), dtype, buffer=nl.shared_hbm)
                  for channels, dtype in ((1, nl.float32), (1, nl.int32), (3, nl.float32), (3, nl.float32))]
        current = [nl.ndarray(source.shape, nl.int32, buffer=nl.shared_hbm) for source in (flags, overflow_count)]
        for dest, source in zip(current, (flags, overflow_count), strict=True):
            nisa.dma_copy(dst=dest, src=source)

        def window(index):
            image(positions, rotations, eye, camera, coordinates, pixel, xy, ones, light, *current, images, index)

        nl.fori_loop(0, total // count, window, unroll=False)
        return (*images, *current)

    return stream


def _build(model, group, pack, segment, *, buckets_only=False):
    check_supported(model)
    height, width = _hw(model)
    # Any resolution: the pixels are drawn in 8 x 16 screen tiles, one window of tiles per device-loop pass.
    tiles, dirs = pixels(model)
    total = max(len(tiles.indices), 1)
    count = total
    if max(height, width) >= 64:
        count = next(size for size in range(segment, 0, -1) if total % size == 0)
    names = ('geom_xpos', 'geom_xmat', 'cam_xpos', 'cam_xmat', 'coordinates', 'pixel', 'xy', 'ones', 'light',
             'flags', 'overflow_count')
    sizes = ((max(1, model.ngeom), 3), (max(1, model.ngeom), 9), (1, 3), (1, 9), (count, 8), (count, 3),
             (2*count, 128), (1, 128), (1, 3), (1, 1), (1, 1))
    frames = group * pack
    cx = setup.ResidentContext(frames)
    fields = {}
    for idx, (name, size) in enumerate(zip(names, sizes, strict=True)):
        cx.G = 1 if idx in (6, 7) else frames
        fields[name] = cx.temp(*size, nl.int32 if idx >= 9 else nl.float32)
    cx.G = group
    scratch = cx.temp(1, BIN_CAPACITY)
    transfer = cx.temp(1, BIN_CAPACITY)
    front = {name: cx.temp(*size) for name, size in zip(names[:5], sizes[:5], strict=True)}
    normal_constant = _normal_constant(*_flat_runs(model)) if model.ncam and not buckets_only else None
    lookup_ids = ()
    if normal_constant is not None:
        cx.G = 1
        fields['normal_lookup'] = (cx.temp(1, normal_constant.shape[3]), cx.temp(1, 128), cx.temp(1, 128))
        lookup_ids = tuple(tile.slot for tile in fields['normal_lookup'])
        cx.G = group
    persistent = cx.begin_stream()
    if model.ncam:
        emit(cx, model, fields, frame_fields=front, pack=pack, segment_size=segment, buckets_only=buckets_only)
    shapes, dtypes, addresses = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.addresses)
    ops = tuple(cx.ops)
    inputs = tuple((128 if idx == 5 else 1, *shape[1:]) for idx, shape in enumerate(shapes[:len(names)]))
    flag_bit = 1 << FLAG_BITS['RASTER_OVERFLOW']
    scratch_id = scratch.slot
    transfer_id = transfer.slot
    front_ids = tuple(row.slot for row in front.values())
    cx.instructions['DMA'] += len(inputs) + len(front_ids) + 2 + int(normal_constant is not None)
    shading = False
    for op, _, _, operand in _flat_ops(ops):
        if op in ('pixels', 'frames'):
            shading = op == 'pixels'
        elif op == 'vertex_table' and not shading:
            cx.instructions['DMA'] += group - 1
            cx.instructions['Tensor'] -= 1
            cx.instructions['Vector'] -= group
        elif op == 'outer':
            cross_partition = pack > 1 and shapes[operand[0]][1] == group
            cx.instructions['Vector'] += frames * (1 + int(cross_partition))
        elif op == 'diagnose':
            cx.instructions['Vector'] += 3 * pack
            cx.instructions['GpSimd'] += pack - 3

    def render(positions, rotations, eye, camera, coordinates, pixel, xy, ones, light, flags, overflow_count,
               images, window):
        slots = [None for _ in shapes]
        narrow = [None for _ in shapes]
        for idx in range(persistent):
            partitions = (128 if idx in (0, 1, 2, 3, 5, 8, *lookup_ids) else
                          (pack if idx in (*front_ids, transfer_id) else 1))
            slots[idx] = nl.ndarray((partitions, *shapes[idx][1:]), dtypes[idx], buffer=nl.sbuf, address=addresses[idx])
            narrow[idx] = slots[idx]
        for idx, arg in enumerate((positions, rotations, eye, camera, coordinates, pixel, xy, ones, light, flags,
                                   overflow_count)):
            dest = slots[idx]
            if window is not None and 4 <= idx <= 6:
                size = dest.shape[2]
                nisa.dma_copy(dst=dest, src=arg[:, :, nl.ds(window * size, size), :])
                if idx == 4:
                    coords = arg.reshape((pack, group, total, 8))
                    nisa.dma_copy(dst=slots[front_ids[idx]], src=coords[:, :, nl.ds(window * count, count), :])
                continue
            nisa.dma_copy(dst=dest, src=arg.broadcast(0, dest.shape[0]) if arg.shape[0] != dest.shape[0] else arg)
            if idx < 5:
                nisa.dma_copy(dst=slots[front_ids[idx]], src=arg.reshape((pack, group, *arg.shape[2:])))
        if normal_constant is not None:
            nisa.dma_copy(dst=slots[lookup_ids[0]], src=_conv.shared_constant(normal_constant))
        if images is None:
            images = [nl.ndarray((128, frames, count, channels), dtype, buffer=nl.shared_hbm)
                      for channels, dtype in ((1, nl.float32), (1, nl.int32), (3, nl.float32), (3, nl.float32))]
        state = dict(pixel_mode=False)

        def run(stream):
            # The compiler keeps no branch inside a no_reorder region: the straight runs between run-time
            # branches are ordered regions of their own, and each branch body orders its own runs.
            straight = []
            for instruction in (*stream, None):
                if instruction is not None and instruction[0] not in ('when', 'when_any'):
                    straight.append(instruction)
                    continue
                if straight:
                    with nl.no_reorder():
                        for item in straight:
                            step(item)
                    straight = []
                if instruction is not None:
                    kind, dst, left, right = instruction
                    # The body runs only when the reduced flag is nonzero. A 'when' source holds the same values
                    # on every partition (the overflow replay), so one partition is reduced; a 'when_any'
                    # source (a curve batch's hits) is first reduced across the partitions.
                    flag = _conv._view(slots, dst)
                    if kind == 'when':
                        source = _conv._view(slots, left)[32:33]
                    else:
                        source = _conv._view(slots, left[1])[:1]
                        nisa.tensor_partition_reduce(dst=source, data=_conv._view(slots, left[0]), op=nl.max)
                    nisa.tensor_reduce(dst=flag[32:33, :1, :, :], data=source, axis=(1, 2, 3), op=nl.max,
                                       engine=nisa.vector_engine)
                    nl.if_else(nisa.scalar_load(flag[32:33, :1, :, :]), lambda body=right: run(body))

        def step(instruction):
            op, dst, left, right = instruction
            pixel_mode = state['pixel_mode']
            active = slots if pixel_mode else narrow
            if op == 'acquire':
                extent = (128 if pixel_mode else pack, *left[1:])
                buf = nl.ndarray(extent, right[0], buffer=nl.sbuf, address=right[1])
                slots[dst] = buf
                narrow[dst] = buf
            elif op == 'release':
                slots[dst] = None
                narrow[dst] = None
            elif op == 'pixels':
                state['pixel_mode'] = True
            elif op == 'frames':
                state['pixel_mode'] = False
            elif op == 'vertex_table' and not pixel_mode:
                target = _conv._view(narrow, dst)
                packet = _conv.shared_constant(right.reshape((1, target.shape[2], 9)))
                for grp in range(group):
                    nisa.dma_copy(dst=target[:, grp], src=packet.broadcast(0, pack))
            elif op == 'outer':
                target = _conv._view(slots, dst)
                size = target.shape[-1]
                source = _conv._view(slots, right)
                for grp in range(frames):
                    moving = slots[scratch_id][:1, grp % group, 0, :size]
                    if pack > 1 and source.shape[0] == pack:
                        lanes = slots[transfer_id][:, grp % group, 0, :size]
                        nisa.tensor_copy(dst=lanes, src=source[:, grp % group, :, 0])
                        nisa.nc_stream_shuffle(dst=moving, src=lanes, shuffle_mask=[grp // group] + [255]*31)
                    else:
                        nisa.tensor_copy(dst=moving, src=source[:1, grp, :, 0])
                    acc = nl.ndarray((128, size), nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=acc, stationary=_conv._view(slots, left)[:1, 0, 0, :], moving=moving,
                                   accumulate=False)
                    nisa.tensor_copy(dst=target[:, grp, 0, :], src=acc, engine=nisa.vector_engine)
            elif op == 'normal_lookup':
                local, ranks = _conv._view(slots, dst), _conv._view(slots, left)
                table, diagonal, hot = (slots[item][:, 0, 0, :] for item in right[:3])
                chunks = right[3]
                for grp in range(frames):
                    nisa.tensor_scalar(dst=diagonal, data=table[:, :128], op0=nl.multiply,
                                       operand0=ranks[:, grp, 0, :], engine=nisa.vector_engine)
                    spread = nl.ndarray((128, 128), nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=spread, stationary=table[:, 128:256], moving=diagonal, accumulate=False)
                    acc = nl.ndarray((128, 3), nl.float32, buffer=nl.psum)
                    for chunk in range(chunks):
                        nisa.tensor_scalar(dst=hot, data=spread, op0=nl.equal,
                                           operand0=table[:, 256+chunk:257+chunk], engine=nisa.vector_engine)
                        column = 256 + chunks + 3 * chunk
                        nisa.nc_matmul(dst=acc, stationary=hot, moving=table[:, column:column+3],
                                       accumulate=chunk > 0)
                    nisa.tensor_copy(dst=local[:, grp, 0, :], src=acc, engine=nisa.vector_engine)
            elif op == 'spread':
                target = _conv._view(slots, dst)
                nisa.tensor_copy(dst=target, src=_conv._view(slots, left).broadcast(3, target.shape[3]))
            elif op == 'static_ranks':
                for grp in range(frames):
                    nisa.iota(dst=slots[dst][:, grp, 0, :], pattern=[[1, right]], offset=left, channel_multiplier=0)
            elif op == 'diagnose':
                overflow = narrow[left]
                for member in range(pack):
                    marked = narrow[scratch_id][:, :, :1, :1].view(nl.int32)
                    extra = narrow[transfer_id][:1, :, :1, :1].view(nl.int32)
                    nisa.nc_stream_shuffle(dst=extra, src=overflow, shuffle_mask=[member] + [255]*31)
                    flag = narrow[dst[0]][:, member*group:(member+1)*group]
                    counter = narrow[dst[1]][:, member*group:(member+1)*group]
                    nisa.tensor_scalar(dst=marked, data=flag, op0=nl.bitwise_or, operand0=flag_bit,
                                       engine=nisa.vector_engine)
                    nisa.tensor_copy_predicated(dst=flag, src=marked, predicate=extra.view(nl.uint32))
                    nisa.tensor_tensor(dst=counter, data1=counter, data2=extra, op=nl.add,
                                       engine=nisa.gpsimd_engine)
            elif op == 'bucket':
                ids, excess, coefficients = (slots[item] for item in dst)
                replicated = slots[transfer_id].view(nl.int32)
                nisa.tensor_copy(dst=replicated, src=excess.broadcast(3, 128))
                values = (ids.view(nl.float32), replicated, coefficients[:, :, :, :3], coefficients[:, :, :, 3:6])
                for image, value in zip(images, values, strict=True):
                    channels = image.shape[3]
                    target = image.ap([[total * channels, frames], [frames * total * channels, 128],
                                       [1, channels]], scalar_offset=window * count + left, indirect_dim=2)
                    nisa.dma_copy(dst=target, src=value)
            elif op == 'write_tile':
                for idx in range(4):
                    if window is None:
                        nisa.dma_copy(dst=images[idx][:, :, left:left+1, :], src=slots[dst[idx]])
                    else:
                        nisa.dma_copy(dst=images[idx][:, :, nl.ds(window * count + left, 1), :],
                                      src=slots[dst[idx]])
            else:
                setup.execute_ops(active, (instruction,), _ray_extra.execute_ops)

        run(ops)
        if window is not None:
            nisa.dma_copy(dst=flags, src=narrow[9])
            nisa.dma_copy(dst=overflow_count, src=narrow[10])
            return
        diag = [nl.ndarray((1, frames, 1, 1), nl.int32, buffer=nl.shared_hbm) for _ in range(2)]
        for idx in range(2):
            nisa.dma_copy(dst=diag[idx], src=narrow[9+idx])
        return (*images, *diag)

    if count < total:
        kernel = _windows(render, inputs, count, total)
        repeats = total // count
        inputs = tuple((*shape[:2], shape[2] * repeats, shape[3]) if 4 <= index <= 6 else shape
                       for index, shape in enumerate(inputs))
        for counts in (cx.instructions, cx.__dict__.get('branched', {})):
            for engine in counts:
                counts[engine] *= repeats
        cx.instructions['DMA'] += 2
    else:
        @nki.jit
        def kernel(positions, rotations, eye, camera, coordinates, pixel, xy, ones, light, flags, overflow_count):
            return render(positions, rotations, eye, camera, coordinates, pixel, xy, ones, light, flags,
                          overflow_count, None, None)

    result = _RasterKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak, kernel,
                           inputs, tuple(np.int32 if idx >= 9 else np.float32 for idx in range(len(inputs))))
    result.tiles, result.directions, result.model = tiles, dirs, model
    result.coordinates = setup.frame_coordinates(model) if model.ncam else None
    result.counter = counter_index('raster_overflow')
    result.frames = frames
    result.window_tiles = count
    result.branched = dict(cx.__dict__.get('branched', {}))
    return result
