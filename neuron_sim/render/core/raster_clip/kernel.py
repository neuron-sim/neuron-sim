"""Frame-parallel closed axial clipping. Stream live bin entries before truncation."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.flags import counter_index
from neuron_sim.runtime.layout_render import BIN_CAPACITY, FLAG_BITS, _hw
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.ray_extra import kernel as _ray_extra
from neuron_sim.render.core.raster import kernel as raster
from neuron_sim.render.core.raster_setup import kernel as setup
from neuron_sim.render.core.raster.static import candidates, check_supported, pixels
from neuron_sim.render.core.raster_clip.static import make_raster_clip
from neuron_sim.render.core.render_mesh import make_render_mesh
from neuron_sim.types import Binding

BINDING = Binding('raster_clip', raster.BINDING.reads, raster.BINDING.writes)
FRONT = Binding('raster_clip_setup', setup.BINDING.reads, setup.BINDING.writes)


def _expand(work, src, rows):
    dst = work.keep(work.cx.temp(rows, src.shape[1]))
    setup._broadcast(work.cx, dst, src)
    return dst


def _inside(work, lower, upper, clip):
    return work.all(work.alu('gte', upper, clip.cols(0)), work.alu('gte', clip.cols(1), lower))


def _packet(cx, fields, geoms, table):
    work = _ray_extra._Math(cx)
    clip = _expand(work, fields['clip'], len(geoms))
    if table is not None:
        vertices = work.keep(setup._vertices(cx, fields, geoms, table))
        coef, active = setup.emit_coefficients(cx, vertices)
        depths = [work.op('neg', vertices.cols(axis)) for axis in (2, 5, 8)]
        lower = work.alu('min', depths[0], work.alu('min', *depths[1:]))
        upper = work.alu('max', depths[0], work.alu('max', *depths[1:]))
        fixed = work.alu('gte', lower, upper)
        overlap = _inside(work, lower, upper, clip)
    else:
        coef, active = setup._planes(cx, fields, 0, geoms)
        rotation = work.keep(setup._poses(cx, fields['geom_xmat'], geoms))
        position = work.keep(setup._poses(cx, fields['geom_xpos'], geoms))
        eye, camera = setup._camera(cx, fields, 0, len(geoms))
        work.keep(eye)
        work.keep(camera)
        normal = work.keep(_math._join(cx, *(rotation.cols(axis) for axis in (2, 5, 8))))
        direction = work.keep(_math.emit_mat_t_vec(cx, camera, normal))
        relative = work.keep(_math.emit_mat_t_vec(cx, camera, work.op('sub', position, eye)))
        fixed = work.all(*(work.op('le', work.op('abs', direction.cols(axis)), 0.) for axis in (0, 1)))
        lower = work.op('neg', relative.cols(2))
        overlap = work.select(fixed, _inside(work, lower, lower, clip), 1.)
    valid = work.all(active, overlap)
    cx.release(active)
    work.finish(valid, fixed, lower)
    return coef, valid, fixed, lower


def _commit(cx, state, depth, valid, geom, face):
    best, winner, normal = state
    work = _ray_extra._Math(cx)
    tie = work.all(work.alu('gte', best, depth), work.op('ge', winner, geom + 1))
    nearer = work.alu('max', work.op('greater', best, depth), tie)
    choose = work.all(valid, work.select(work.op('ge', winner, 0.), nearer, 1.))
    cx.issue('copy_if', best, depth, choose)
    cx.issue('copy_if', winner, work.const(best, geom), choose)
    for axis in range(3):
        cx.issue('copy_if', normal.cols(axis), face.cols(axis), choose)
    work.finish()


def _flat(cx, fields, state, rays, bounds, masks, packet, row, geom, local):
    work = _ray_extra._Math(cx)
    rows = rays.shape[0]
    coef, _, fixed, lower = packet
    live = work.keep(cx.temp(rows, 1))
    for index, mask in enumerate(masks):
        setup._broadcast(cx, live.rows(index * 128, 128), mask.rows(row, 1))
    for edge in range(4):
        item = _ray_extra._Math(cx)
        vector = _expand(item, coef.rows(row, 1).cols(3 * edge, 3), rows)
        value = item.keep(_math.emit_dot3(cx, vector, rays))
        if edge < 3:
            cx.issue('mul', live, live, item.op('ge', value, 0.))
            item.finish()
        else:
            item.finish(value)
            work.keep(value)
    live = work.all(live, work.op('greater', value, work.const(value, 0.)))
    depth = work.op('recip_exact', work.select(live, value, 1.))
    depth = work.select(_expand(work, fixed.rows(row, 1), rows), _expand(work, lower.rows(row, 1), rows), depth)
    valid = work.all(live, _inside(work, depth, depth, bounds))
    unit = work.keep(cx.temp(1, 3))
    for axis in range(3):
        cx.issue('fill', unit.cols(axis), unit.cols(axis), float(local[axis]))
    face = work.keep(_math.emit_mat_vec(cx, fields['geom_xmat'].rows(geom, 1), unit))
    _commit(cx, state, depth, valid, geom, _expand(work, face, rows))
    work.finish()


def _curves(cx, model, fields, state, rays, bounds, curves):
    """Fold pixel rows into G for the existing single-ray curved emitter."""
    work = _ray_extra._Math(cx)
    rows = rays.shape[0]
    camera = _expand(work, fields['cam_xmat'], rows)
    world = work.keep(_math.emit_mat_vec(cx, camera, rays))
    depth, face = work.keep(cx.temp(rows, 1)), work.keep(cx.temp(rows, 3))
    cx.G *= rows
    packed = {}
    for name in ('geom_xpos', 'geom_xmat', 'cam_xpos'):
        source = fields[name]
        target = work.keep(cx.temp(*source.shape))
        cx.ops.append(('repeat_pose', target.slot, source.slot, rows))
        cx.instructions['Vector'] += 1
        packed[name] = target
    ray = work.keep(cx.temp(1, 3))
    cx.ops.append(('reshape', ray.slot, world.slot, None))
    cx.instructions['Vector'] += 1
    for kind, group in curves:
        for geom in group:
            item = _ray_extra._Math(cx)
            candidate = item.const(ray.cols(0), -1)
            winner = item.const(candidate, -1)
            normal = item.const(ray, 0)
            raster._curve(cx, model, packed, ray, kind, [int(geom)], candidate, winner, normal)
            cx.ops.append(('reshape', depth.slot, candidate.slot, None))
            cx.ops.append(('reshape', face.slot, normal.slot, None))
            cx.instructions['Vector'] += 2
            item.finish()
            cx.G //= rows
            valid = _inside(item, depth, depth, bounds)
            _commit(cx, state, depth, valid, int(geom), face)
            item.finish()
            cx.G *= rows
    cx.G //= rows
    work.finish()


def _shade(cx, model, fields, state):
    best, winner, normal = state
    work = _ray_extra._Math(cx)
    if model.nlight:
        light = work.op('neg', fields['light'])
    else:
        light = work.keep(_math._join(cx, *(fields['cam_xmat'].cols(axis) for axis in (2, 5, 8))))
    product = work.keep(_math.emit_dot3(cx, normal, _expand(work, light, best.shape[0])))
    shade = work.op('offset', work.op('scale', work.alu('max', product, work.const(product, 0.)), .7), .3)
    rgb = work.const(normal, 0.)
    for geom in range(model.ngeom):
        item = _ray_extra._Math(cx)
        match = item.all(item.op('ge', winner, geom), item.op('le', winner, geom))
        for axis in range(3):
            color = item.op('scale', shade, float(model.geom_rgba[geom, axis]))
            cx.issue('copy_if', rgb.cols(axis), color, match)
        item.finish()
    work.finish(rgb)
    return rgb


def emit(cx, model, fields, *, image, span, batch):
    mesh = make_render_mesh(model)
    _, _, flat, curves = candidates(model)
    tiles = fields['coordinates'].shape[0]
    for start in range(0, tiles, span):
        count = min(tiles - start, span)
        work = _ray_extra._Math(cx)
        if image:
            rows = count * 128
            rays = fields['pixel'].rows(start * 128, rows)
            bounds = _expand(work, fields['clip'], rows)
            state = work.const(rays.cols(0), -1), work.const(rays.cols(0), -1), work.const(rays, 0)
            totals = [work.keep(setup._alloc(cx, 1, 1, nl.int32)) for _ in range(count)]
        else:
            buckets = [setup._state(cx) for _ in range(count)]
        seen = 0
        for prims, geoms, table in setup._batches(mesh, batch, flat):
            packet = _packet(cx, fields, geoms, table)
            coef, valid = packet[:2]
            masks = []
            for index in range(count):
                tile = fields['coordinates'].rows(start + index, 1)
                left, top, right, bottom = (tile.cols(axis) for axis in range(4))
                corners = ((left, top), (right, top), (right, bottom), (left, bottom))
                keep, key = setup.emit_tile(cx, coef, valid, corners, (tile.cols(4), tile.cols(5)))
                masks.append(keep)
                if image:
                    total = totals[index].ref()
                    size = cx.temp(1, 1, nl.int32)
                    cx.ops.append(('count', size.ref(), keep.ref(), None))
                    cx.ops.append(('compact_add_int32', total, total, size.ref()))
                    cx.instructions['Vector'] += cx.G
                    cx.instructions['GpSimd'] += 1
                    cx.release(size)
                else:
                    setup._merge(cx, buckets[index], keep, key, coef, prims, seen)
                cx.release(key)
            if image:
                for row, geom in enumerate(geoms):
                    if flat[prims[row]]:
                        local = mesh.tri_normal[prims[row]] if table is not None else (0., 0., 1.)
                        _flat(cx, fields, state, rays, bounds, masks, packet, row, int(geom), local)
            for tile in (*packet, *masks):
                cx.release(tile)
            seen += len(geoms)
        if image:
            if curves:
                _curves(cx, model, fields, state, rays, bounds, curves)
            rgb = work.keep(_shade(cx, model, fields, state))
            ids = work.keep(cx.temp(rows, 1, nl.int32))
            cx.issue('copy', ids, state[1])
            for index, field in enumerate((state[0], ids, rgb, state[2])):
                cx.ops.append(('store', index, field.slot, start * 128))
                cx.instructions['DMA'] += 1
            for index, total in enumerate(totals):
                length = work.keep(cx.temp(1, 1, nl.int32))
                overflow = work.keep(cx.temp(1, 1, nl.int32))
                cx.ops.append(('limits', (length.slot, overflow.slot), total.ref(), None))
                cx.ops.append(('store', 4, overflow.slot, start + index))
                cx.instructions['Vector'] += 2
                cx.instructions['GpSimd'] += 1
                cx.instructions['DMA'] += 1
        else:
            setup._deliver(cx, buckets, fields['coordinates'], start, span, _store_bins, None)
        work.finish()


def _store_bins(cx, segment):
    for offset in range(segment.count):
        for index, items in enumerate((segment.indices, segment.coefficients, segment.overflow, segment.lengths)):
            cx.ops.append(('store', index, items[offset].slot, segment.start + offset))
            cx.instructions['DMA'] += 1


class ClipKernel(_conv.Kernel):
    def batches(self, data, intervals=None):
        if data.dtype != np.float32:
            raise TypeError('raster clip requires float32 Data')
        clip = self.clip if intervals is None else make_raster_clip(self.model, intervals)
        if clip is None:
            raise ValueError('provide camera intervals at build or launch')
        width = 128 * self.G
        frames = data.nenv * self.model.ncam
        for start in range(0, frames, width):
            env, cam = np.divmod(start + np.arange(width) % min(width, frames - start), self.model.ncam)
            inputs = [data.geom_xpos[env], data.geom_xmat[env], data.cam_xpos[env, cam], data.cam_xmat[env, cam],
                      self.coordinates[cam], clip[cam]]
            if self.image:
                inputs.extend((self.directions[cam], data.light_xdir[env, :1] if self.model.nlight else
                               np.zeros((width, 3), np.float32)))
            yield tuple(np.ascontiguousarray(value, dtype=np.float32).reshape(shape) if value.size else
                        np.zeros(shape, np.float32) for value, shape in zip(inputs, self.shapes, strict=True))

    def unpack(self, data, outputs):
        if not self.image:
            return outputs
        result = {}
        valid = self.tiles.valid.ravel()
        for name, value in zip(self.writes[:4], outputs[:4], strict=True):
            frame = np.empty_like(getattr(data, name))
            frame.reshape(*frame.shape[:2], -1, value.shape[-1])[:, :, self.tiles.indices.ravel()[valid]] = (
                value[:, :, valid])
            result[name] = frame
        overflow = outputs[4].sum(axis=(1, 2), dtype=np.int32)
        counts = data.overflow_count.copy()
        counts[:, counter_index('raster_overflow')] += overflow
        flags = data.flags | ((overflow > 0).astype(np.int32) << FLAG_BITS['RASTER_OVERFLOW'])
        return data.replace(**result, flags=flags, overflow_count=counts)

    def render(self, data, launch, intervals=None):
        batches = [launch(*args) for args in self.batches(data, intervals)]
        shape = data.nenv, self.model.ncam
        outputs = tuple(np.concatenate([value.reshape(-1, *value.shape[2:]) for value in field])[:np.prod(shape)]
                        .reshape(*shape, *field[0].shape[2:]) for field in zip(*batches, strict=True))
        return self.unpack(data, outputs)

    def simulate(self, data, intervals=None):
        return self.render(data, self.simulate_batch, intervals)


def _build(model, clip, group, image):
    model = model.cast(np.float32)
    check_supported(model)
    if not all(0 < size <= 64 for size in _hw(model)):
        raise ValueError('raster requires dimensions in 1..64')
    tiles, directions = pixels(model)
    count = len(tiles.indices)
    names = (*FRONT.reads, 'coordinates', 'clip')
    sizes = ((max(1, model.ngeom), 3), (max(1, model.ngeom), 9), (1, 3), (1, 9), (count, 8), (1, 2))
    binding = BINDING if image else FRONT
    outputs = FRONT.writes
    layouts = ((count, BIN_CAPACITY), (count, BIN_CAPACITY, 12), (count,), (count,))
    types = (nl.int32, nl.float32, nl.int32, nl.int32)
    if image:
        names += ('pixel', 'light')
        sizes += ((128 * count, 3), (1, 3))
        outputs = (*BINDING.writes[:4], 'overflow')
        layouts = tuple((128 * count, channels) for channels in (1, 1, 3, 3)) + ((count,),)
        types = (nl.float32, nl.int32, nl.float32, nl.float32, nl.int32)
    span, batch = min(count, 6), 256
    while True:
        cx = setup.ResidentContext(group)
        fields = {name: cx.temp(*size) for name, size in zip(names, sizes, strict=True)}
        persistent = cx.begin_stream()
        try:
            emit(cx, model, fields, image=image, span=span, batch=batch)
            break
        except _conv.CapacityError:
            if span > 1:
                span = (span + 1) // 2
            elif batch > 1:
                batch //= 2
            else:
                raise
    shapes, dtypes, addresses = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.addresses)
    ops = tuple(cx.ops)
    cx.instructions['DMA'] += persistent

    def lower(inputs):
        slots = setup.resident_slots(shapes, dtypes, addresses, persistent)
        for index, arg in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=arg)
        out = [nl.ndarray((128, group, *layout), types[index], buffer=nl.shared_hbm)
               for index, layout in enumerate(layouts)]
        with nl.no_reorder():
            for instruction in ops:
                op, dest, src, start = instruction
                if op == 'repeat_pose':
                    source = slots[src]
                    expanded = source.reshape((128, group, 1, *source.shape[2:])).broadcast(2, start)
                    nisa.tensor_copy(dst=slots[dest].reshape(expanded.shape), src=expanded)
                elif op == 'reshape':
                    nisa.tensor_copy(dst=slots[dest], src=slots[src].reshape(slots[dest].shape))
                elif op == 'store':
                    value = slots[src]
                    if image and dest < 4:
                        nisa.dma_copy(dst=out[dest][:, :, start:start+value.shape[2], :], src=value)
                    elif not image and dest == 0:
                        nisa.dma_copy(dst=out[dest][:, :, start, :], src=value[:, :, :, 0])
                    elif not image and dest == 1:
                        nisa.dma_copy(dst=out[dest][:, :, start, :, :], src=value)
                    else:
                        nisa.dma_copy(dst=out[dest][:, :, start], src=value[:, :, 0, 0])
                else:
                    setup.execute_ops(slots, (instruction,), _ray_extra.execute_ops)
        return tuple(out)

    @nki.jit
    def front(positions, rotations, eye, camera, coordinates, bounds):
        return lower((positions, rotations, eye, camera, coordinates, bounds))

    @nki.jit
    def frame(positions, rotations, eye, camera, coordinates, bounds, pixel, light):
        return lower((positions, rotations, eye, camera, coordinates, bounds, pixel, light))

    kernel = ClipKernel(binding.segment, binding.reads, binding.writes, group, cx.instructions, cx.peak,
                        frame if image else front, shapes[:persistent], input_names=names, output_names=outputs)
    kernel.model, kernel.image, kernel.clip = model, image, clip
    kernel.coordinates = setup.frame_coordinates(model)
    kernel.tiles, kernel.directions = tiles, directions
    return kernel


def _plan(model, intervals, group, image):
    clip = None if intervals is None else make_raster_clip(model, intervals, dtype=np.float32)
    key = (__name__, image, group, None if clip is None else clip.tobytes())
    return model.cache(key, lambda: _build(model, clip, group, image))


def build_setup(model, intervals=None, G=1):
    """Build the local-coefficient front end; bounds may instead be passed to batches."""
    return _plan(model, intervals, G, False)


def build(model, intervals=None, G=1):
    """Build the independent image leaf with optional default camera intervals."""
    return _plan(model, intervals, G, True)


def sbuf_bytes(model, G=1):
    return build(model, G=G).sbuf_peak
