"""Resident pinhole frame, starting at current world-space poses."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_render import TILE_COLS, TILE_ROWS, _hw
from neuron_sim.runtime import conv as _conv
from neuron_sim.render.core.raster import kernel as raster
from neuron_sim.render.lighting.render_light_step import kernel as render_light_step
from neuron_sim.runtime.resident_plan import Plan, Stage
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="render_light_resident",
    summary="Resident pinhole frame that rasterises and shades from current world-space poses.",
    reference=(),
    kernel=("build", "BINDING"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="resident",
)

BINDING = Binding('render_light_resident', ('geom_xpos', 'geom_xmat', 'cam_xpos', 'cam_xmat',
                                            'light_xpos', 'light_xdir'),
                  ('raster_depth', 'raster_geomid', 'raster_normal', 'raster_rgb'),
                  calls=('raster', 'render_light_step'))


def _camera_tables(leaf, camera):
    rays = leaf.directions[camera]
    tables = (leaf.coordinates[camera], rays.transpose(1, 0, 2)[:, None],
              rays[:, :, :2].transpose(0, 2, 1), np.ones(128, np.float32))
    return tuple(np.broadcast_to(value.reshape(shape[0], 1, *shape[2:]), shape).copy()
                 for value, shape in zip(tables, leaf.shapes[4:8], strict=True))


def _surfaces(model):
    leaf = raster.build(model)
    image = leaf.function.func
    frames = leaf.frames
    height, width = _hw(model)
    cameras = model.ncam
    rows = cameras * height * width
    tables = tuple(_camera_tables(leaf, camera) for camera in range(cameras))
    shapes = leaf.shapes
    blank = np.zeros(shapes[9], np.int32)
    ports = (('cam_xpos', cameras, 3), ('cam_xmat', cameras, 9), ('geom_xpos', model.ngeom, 3),
             ('geom_xmat', model.ngeom, 9), ('light_xdir', model.nlight, 3))
    reads = tuple(name for name, count, _ in ports if count)
    inputs = tuple((128, count, width) for _, count, width in ports if count)
    outputs = BINDING.writes[:3]
    padding = tuple(np.zeros(shapes[index], np.float32) for index in (0, 1, 2, 3, 8))
    origins = ((top, left) for top in range(0, height, TILE_ROWS) for left in range(0, width, TILE_COLS))
    blocks = tuple((tile, top, left, min(TILE_ROWS, height - top), min(TILE_COLS, width - left))
                   for tile, (top, left) in enumerate(origins))
    tiles = len(blocks)

    @nki.jit
    def kernel(cam_xpos, cam_xmat, geom_xpos=None, geom_xmat=None, light_xdir=None):
        if not model.ngeom:
            light_xdir, geom_xpos = geom_xpos, None
        dense = [nl.ndarray((128, rows, channels), dtype, buffer=nl.shared_hbm)
                 for channels, dtype in ((1, nl.float32), (1, nl.int32), (3, nl.float32))]
        zero = _conv.shared_constant(blank)
        def render_camera(camera):
            coords, pixel, xy, ones = [_conv.shared_constant(table) for table in tables[camera]]

            def render(batch):
                start = batch * frames
                packed = []
                for index, source in enumerate((geom_xpos, geom_xmat, cam_xpos, cam_xmat, light_xdir)):
                    if source is None:
                        packed.append(_conv.shared_constant(padding[index]))
                    else:
                        shape = shapes[8 if index == 4 else index]
                        dest = nl.ndarray(shape, nl.float32, buffer=nl.shared_hbm)
                        stride = source.shape[1] * source.shape[2]
                        offset = camera * source.shape[2] if index in (2, 3) else 0
                        view = source.ap([[stride, frames], [1, shape[2] * shape[3]]], offset=offset,
                                         scalar_offset=start, indirect_dim=0)
                        nisa.dma_copy(dst=dest.reshape(view.shape), src=view)
                        packed.append(dest)
                depth, geomid, _, normal, _, _ = image(*packed[:4], coords, pixel, xy, ones, packed[4], zero, zero)
                for source, dest in zip((depth, geomid, normal), dense, strict=True):
                    channels = source.shape[3]
                    for tile, top, left, high, wide in blocks:
                        origin = (camera * height + top) * width + left
                        src = source.ap([[tiles * channels, frames], [TILE_COLS * frames * tiles * channels, high],
                                         [frames * tiles * channels, wide], [1, channels]], offset=tile * channels)
                        dst = dest.ap([[rows * channels, frames], [width * channels, high], [channels, wide],
                                       [1, channels]], offset=origin * channels, scalar_offset=start, indirect_dim=0)
                        nisa.dma_copy(dst=dst, src=src)

            nl.fori_loop(0, 128 // frames, render, unroll=False)

        for camera in range(cameras):
            render_camera(camera)
        return tuple(dense)

    instructions = {key: value * cameras for key, value in leaf.instructions.items()}
    instructions['DMA'] += cameras * (len(reads) + len(outputs) * tiles)
    return _conv.Kernel('raster_surfaces', reads, outputs, 1, instructions, leaf.sbuf_peak, kernel, inputs)


def build(model):
    """Return a G=1 plan; the caller supplies the current geom and camlight ports."""
    if not model.ncam:
        return Plan({}, {}, (), {})
    surface = model.cache((__name__, 'surfaces'), lambda: _surfaces(model.cast(np.float32)))
    light = render_light_step.build(model)
    poses = {name: name for name in surface.reads}
    hits = {name: 'current_' + name for name in surface.writes}
    lighting = {name: hits.get(name, name) for name in light.input_names}
    inputs = {**poses, **{name: name for name in lighting if name not in hits}}
    color = {'raster_rgb': 'lit_rgb'}
    outputs = {**hits, **color}
    return Plan(inputs, {value: name for name, value in outputs.items()}, (
        Stage('raster', surface, poses, hits),
        Stage('render_light_step', light, lighting, color),
    ), outputs)
