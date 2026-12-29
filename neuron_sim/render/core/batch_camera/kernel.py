"""One launch with a device loop over packed environment groups."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout import _counter_count
from neuron_sim.runtime.layout_render import TILE_COLS, TILE_ROWS, _hw
from neuron_sim.runtime import conv as _conv
from neuron_sim.render.core.raster import kernel as raster
from neuron_sim.render.lighting.render_light_resident import _camera_tables
from neuron_sim.render.core.batch_camera.static import BINDING, prepare_terrain


def _kernel(model, leaf, groups):
    frames = leaf.frames
    padded = groups * frames
    cameras = model.ncam
    height, width = _hw(model)
    pixels = height * width
    tiles = len(leaf.tiles.indices)
    tables = tuple(_camera_tables(leaf, cam) for cam in range(cameras))
    image = leaf.function.func
    shapes = leaf.shapes
    inputs = tuple((padded, cameras if index in (2, 3) else 1, *shapes[index][2:])
                   for index in (0, 1, 2, 3, 8, 9, 10))
    blocks = tuple((top, left, min(TILE_ROWS, height-top), min(TILE_COLS, width-left))
                   for top in range(0, height, TILE_ROWS) for left in range(0, width, TILE_COLS))

    @nki.jit
    def kernel(positions, rotations, eyes, cameras_world, lights, flags, counts):
        dense = [nl.ndarray((padded, cameras, pixels, channels), dtype, buffer=nl.shared_hbm)
                 for channels, dtype in ((1, nl.float32), (1, nl.int32), (3, nl.float32), (3, nl.float32))]
        diagnostics = [nl.ndarray((padded, 1), nl.int32, buffer=nl.shared_hbm) for _ in range(2)]
        constants = [[_conv.shared_constant(table) for table in row] for row in tables]

        def render(group):
            start = group * frames

            def gather(source, index, cam):
                shape = shapes[index]
                size = shape[2] * shape[3]
                packed = nl.ndarray(shape, source.dtype, buffer=nl.shared_hbm)
                view = source.ap([[source.shape[1] * size, frames], [1, size]], offset=cam * size,
                                 scalar_offset=start, indirect_dim=0)
                nisa.dma_copy(dst=packed.reshape(view.shape), src=view)
                return packed

            pos = gather(positions, 0, 0)
            rot = gather(rotations, 1, 0)
            light = gather(lights, 8, 0)
            flag = gather(flags, 9, 0)
            count = gather(counts, 10, 0)
            for cam in range(cameras):
                eye = gather(eyes, 2, cam)
                camera = gather(cameras_world, 3, cam)
                result = image(pos, rot, eye, camera, *constants[cam], light, flag, count)
                flag, count = result[4], result[5]
                for index in range(4):
                    source, target = result[index], dense[index]
                    channels = source.shape[3]
                    stride = frames * tiles * channels
                    for tile, (top, left, high, wide) in enumerate(blocks):
                        src = source.ap([[tiles * channels, frames], [TILE_COLS * stride, high],
                                         [stride, wide], [1, channels]], offset=tile * channels)
                        dst = target.ap([[cameras * pixels * channels, frames], [width * channels, high],
                                         [channels, wide], [1, channels]], scalar_offset=start, indirect_dim=0,
                                        offset=(cam * pixels + top * width + left) * channels)
                        nisa.dma_copy(dst=dst, src=src)
            for index, value in enumerate((flag, count)):
                dst = diagnostics[index].ap([[1, frames], [1, 1]], scalar_offset=start, indirect_dim=0)
                nisa.dma_copy(dst=dst, src=value.reshape((frames, 1)))

        nl.fori_loop(0, groups, render, unroll=False)
        return (*dense, *diagnostics)

    instructions = {key: count * cameras for key, count in leaf.instructions.items()}
    instructions['DMA'] += 7 + cameras * (2 + 4 * tiles)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, 1, instructions, leaf.sbuf_peak,
                        kernel, inputs, (np.float32,) * 5 + (np.int32,) * 2)


def _scene(m, G):
    if G != 1:
        raise ValueError('batch_camera requires G=1')
    model = m.cast(np.float32)
    if model.ncam and model.nhfield and prepare_terrain(model).ntri > 16384:
        raise _conv.CapacityError('terrain exceeds the unrolled raster program budget')
    return model


def build_resident(m, G=1, rows=128):
    """One device-loop raster executable per physical 128-row batch, drawing its first ``rows`` rows."""
    from neuron_sim.runtime.resident_plan import Plan, Stage

    model = _scene(m, G)
    if not model.ncam:
        return Plan({}, {}, (), {})
    from neuron_sim.render.core.raster_device import PART
    from neuron_sim.runtime.resident_plan import Tensor

    kernel = raster.build_resident(model, _counter_count(model), rows, split=True)
    kernel.segment = BINDING.segment
    ports = {name: name for name in kernel.input_names}
    inputs = {name: name for name in ports if name != PART}
    auxiliary = {}
    if PART in ports:
        # The first pack of each launch of a split batch: given by the launcher, not a field.
        inputs[PART] = auxiliary[PART] = Tensor((1,), np.int32)
    outputs = {name: 'frame_' + name for name in kernel.writes}
    stage = Stage(BINDING.segment, kernel, ports, outputs, auxiliary=auxiliary)
    return Plan(inputs, {value: name for name, value in outputs.items()}, (stage,), outputs)


def build(m, G=1):
    model = _scene(m, G)
    if not model.ncam:
        return _conv.LocalPlan(lambda data, launch: data)
    leaf = raster.build(model)

    def run(data, launch):
        if not data.nenv:
            return data
        groups = (data.nenv + leaf.frames - 1) // leaf.frames
        built = model.cache((__name__, groups), lambda: _kernel(model, leaf, groups))
        env = np.arange(groups * leaf.frames)
        env[env >= data.nenv] = 0
        values = (data.geom_xpos, data.geom_xmat, data.cam_xpos, data.cam_xmat, data.light_xdir[:, :1],
                  data.flags, data.overflow_count[:, leaf.counter])
        args = tuple(np.ascontiguousarray(value[env]).reshape(shape) if value.size else np.zeros(shape, dtype)
                     for value, shape, dtype in zip(values, built.shapes, built.dtypes, strict=True))
        outputs = launch(built, *args)
        images = {name: value[:data.nenv].reshape(getattr(data, name).shape)
                  for name, value in zip(BINDING.writes[:4], outputs[:4], strict=True)}
        counts = data.overflow_count.copy()
        counts[:, leaf.counter] = outputs[5][:data.nenv, 0]
        return data.replace(**images, flags=outputs[4][:data.nenv, 0], overflow_count=counts)

    return _conv.LocalPlan(run)
