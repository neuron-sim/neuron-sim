"""Current-frame camlight and raster launches followed by fused receiver/occluder queries."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_render import _hw
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.ray_extra import kernel as _ray_extra
from neuron_sim.rigid.core.camlight import kernel as camlight
from neuron_sim.render.core.raster import kernel as raster
from neuron_sim.render.lighting.shadow_visibility import kernel as shadow_visibility
from neuron_sim.render.core.raster.static import pixels
from neuron_sim.render.lighting.render_shadow_step.static import BINDING, DIRECTIONAL, ShadowFrame, light_ids


def emit(cx, model, constants):
    fields = cx.fields
    work = _ray_extra._Math(cx)
    owner, depth = fields['geomid'], fields['depth']
    valid = work.all(work.op('ge', owner, 0.), work.op('lt', owner, float(model.ngeom)),
                     work.op('greater', depth, work.const(depth, 0)),
                     work.op('le', depth, float(np.finfo(np.float32).max)))
    cx.issue('copy', fields['surface'], valid)
    world = work.keep(_math.emit_mat_vec(cx, fields['cam_xmat'], fields['pixel']))
    for axis in range(3):
        point = work.at(fields['cam_xpos'].cols(axis), world.cols(axis), depth)
        cx.issue('copy', fields['pnt'].cols(axis), work.select(valid, point, 0.))
    mode = fields['mode']
    fields['positional'] = mode.cols(0)
    source = fields['source']
    fields['light'] = work.keep(cx.temp(1, 3))
    for axis in range(3):
        component = work.select(fields['positional'], source.cols(axis), source.cols(axis + 3))
        cx.issue('copy', fields['light'].cols(axis), component)
    fields['valid'] = work.all(valid, mode.cols(1), mode.cols(2))
    work.finish(fields['valid'], fields['light'])
    shadow_visibility.emit(cx, model, constants)
    cx.release(fields['valid'])
    cx.release(fields['light'])
    unshadowed = work.op('mul', fields['surface'], mode.cols(1))
    cx.issue('copy_if', fields['visible'], unshadowed, work.op('le', mode.cols(2), 0.))
    work.finish()


class _FrameKernel(_conv.Kernel):
    def _queries(self, frame, ids):
        model = self.model
        width = 128 * self.G
        slots = max(1, len(ids))
        count = frame.raster_depth.size * slots
        for start in range(0, count, width):
            index = np.arange(start, start + width)
            index[index >= count] = 0
            image, slot = divmod(index, slots)
            line, col = divmod(image, self.rays.shape[2])
            view, row = divmod(line, self.rays.shape[1])
            env, camera = divmod(view, model.ncam)
            pixel = (env, camera, row, col)
            if len(ids):
                light = ids[slot]
                positional = model.light_type[light] != DIRECTIONAL
                mode = np.stack((positional, model.light_active[light], model.light_castshadow[light]), axis=1)
                source = np.concatenate((frame.light_xpos[env, light], frame.light_xdir[env, light]), axis=1)
            else:
                source = np.zeros((width, 6), np.float32)
                mode = np.zeros((width, 3), np.float32)
            inputs = (frame.geom_xpos[env], frame.geom_xmat[env], frame.cam_xpos[env, camera],
                      frame.cam_xmat[env, camera], self.rays[camera, row, col], frame.raster_depth[pixel],
                      frame.raster_geomid[pixel], source, mode)
            args = tuple(np.ascontiguousarray(value, dtype).reshape(shape) if value.size else np.zeros(shape, dtype)
                         for value, shape, dtype in zip(inputs, self.shapes, self.dtypes, strict=True))
            yield start, min(width, count - start), args

    def batches(self, frame, *, light_id=None):
        """Physical receiver batches; frame is the output of the raster stage."""
        for _, _, args in self._queries(frame, light_ids(self.model, light_id)):
            yield args

    def simulate(self, d, *, light_id=None):
        if d.dtype != np.float32:
            raise TypeError('render_shadow_step requires float32 Data')
        ids = light_ids(self.model, light_id)
        posed = self.poses.simulate(d) if self.poses.output_names else d
        frame = self.raster.simulate(posed)
        shape = frame.raster_depth.shape
        position = np.empty((*shape, 3), np.float32)
        valid = np.empty(shape, bool)
        outputs = tuple(np.empty((*shape, len(ids)), dtype) for dtype in (bool, np.float32, np.int32))
        stride = max(1, len(ids))
        for start, size, args in self._queries(frame, ids):
            points, surface, *queries = self.simulate_batch(*args)
            first = -start % stride
            indices = (start + np.arange(first, size, stride)) // stride
            position.reshape(-1, 3)[indices] = points.reshape(-1, 3)[first:size:stride]
            valid.flat[indices] = surface.ravel()[first:size:stride]
            if len(ids):
                for dst, src in zip(outputs, queries, strict=True):
                    dst.flat[start:start + size] = src.ravel()[:size]
        return ShadowFrame(frame, ids, position, valid, *outputs)


def _build(model, group, lanes=None):
    poses = camlight.build(model, group)
    image = raster.build(model, group)
    lanes = group if lanes is None else lanes
    tiles, directions = pixels(model)
    rays = np.empty((model.ncam, tiles.valid.sum(), 3), np.float32)
    rays[:, tiles.indices[tiles.valid]] = directions[:, tiles.valid]
    cx = _conv.Context(lanes)
    count = max(1, model.ngeom)
    inputs = ('geom_xpos', 'geom_xmat', 'cam_xpos', 'cam_xmat', 'pixel', 'depth', 'geomid', 'source', 'mode')
    outputs = ('pnt', 'surface', *shadow_visibility.BINDING.writes)
    for name, width in zip(inputs + outputs, (3, 9, 3, 9, 3, 1, 1, 6, 3, 3, 1, 1, 1, 1), strict=True):
        cx.fields[name] = cx.temp(count if name.startswith('geom_') else 1, width)
    emit(cx, model, shadow_visibility._groups(model))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(geom_xpos, geom_xmat, cam_xpos, cam_xmat, pixel, depth, geomid, source, mode):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, arg in enumerate((geom_xpos, geom_xmat, cam_xpos, cam_xmat, pixel, depth, geomid, source, mode)):
            nisa.dma_copy(dst=slots[index], src=arg)
        _ray_extra.execute_ops(slots, ops)
        results = []
        for index, dtype in enumerate((nl.float32, nl.int32, nl.int32, nl.float32, nl.int32)):
            result = nl.ndarray(shapes[9 + index], dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[9 + index])
            results.append(result)
        return tuple(results)

    dtypes = tuple(np.int32 if name == 'geomid' else np.float32 for name in inputs)
    built = _FrameKernel(BINDING.segment, BINDING.reads, BINDING.writes, lanes, cx.instructions,
                         max(poses.sbuf_peak, image.sbuf_peak, cx.slot_bytes), kernel, shapes[:len(inputs)],
                         dtypes, inputs, outputs)
    built.model, built.poses, built.raster = model, poses, image
    built.rays = rays.reshape(model.ncam, *_hw(model), 3)
    return built


def build(m, G=1, *, lanes=None):
    """The step's poses, raster and query kernels with ``G`` environments per partition; ``lanes`` (default ``G``)
    packs the receiver queries ``128 * lanes`` to a launch (a host stage launches the query kernel on its own, where
    every launch costs a round trip). Every query is computed by the same operations whatever ``lanes``."""
    model = m.cast(np.float32)
    lanes = G if lanes is None else lanes
    return model.cache((__name__, G, lanes), lambda: _build(model, G, lanes))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak


def run(m, d, *, light_id=None):
    return build(m).simulate(d, light_id=light_id)
