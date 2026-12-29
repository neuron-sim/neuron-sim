"""Adapt resident 128-environment batches to the pixel-parallel raster leaf."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_render import TILE_COLS, TILE_ROWS, _hw
from neuron_sim.runtime import conv as _conv

OPERATOR = Operator(
    name="raster_device",
    summary="Adapter from resident 128-environment batches to the pixel-parallel raster leaf.",
    reference=(),
    kernel=("build", "LAUNCH_SECONDS", "SECONDS_PER_INSTRUCTION", "PART"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


# One launch must finish well inside the Neuron runtime's 30 s execution limit (NRT_TIMEOUT). On a trn2 chip
# (r2, 2026-12-29) the resident raster ran 0.21 to 0.37 us per instruction it counts; 0.5 us bounds that.
LAUNCH_SECONDS = 10.0
SECONDS_PER_INSTRUCTION = 0.5e-6
PART = 'raster_part'


def build(model, leaf, counters, rows=128, split=False):
    """One executable for a 128-row batch that draws its first ``rows`` rows (whole packs of ``leaf.frames``).

    The batch's other rows are padding: their images are not drawn and their flags and counters are copied
    through. A Sim of fewer than 128 environments passes its size, so it pays for its own rows only.

    With ``split``, a batch whose packs would take longer than ``LAUNCH_SECONDS`` (estimated from the counted
    instructions) is drawn by several launches of the same executable: its first input, ``raster_part``
    (one int32 per row, all equal), is the first pack a launch draws, and ``kernel.parts`` lists the first pack
    of each launch (the last one starts early enough to end at the last pack; a pack drawn twice is drawn
    the same). Every launch writes only its packs' rows and the padding rows, so the launches of a batch
    together write every row once more or less, never a different value.
    """
    if type(rows) is not int or not 0 < rows <= 128:
        raise ValueError(f'rows must be an int in 1..128, got {rows!r}')
    height, width = _hw(model)
    cameras = model.ncam
    frames = leaf.frames
    shapes = leaf.shapes
    image = leaf.function.func
    column = leaf.counter
    tables = tuple(np.stack(values) for values in zip(*(leaf.camera_tables(camera) for camera in range(cameras)),
                                                     strict=True))
    padding = tuple(np.zeros(shapes[index], np.float32) for index in (0, 1, 2, 3, 8))
    ports = (('cam_xpos', cameras, 3), ('cam_xmat', cameras, 9), ('geom_xpos', model.ngeom, 3),
             ('geom_xmat', model.ngeom, 9), ('light_xdir', model.nlight, 3))
    passes = min(-(-rows // frames), 128 // frames)
    per_pass = cameras * sum(leaf.instructions.values())
    count = passes
    if split:
        count = max(1, min(passes, int(LAUNCH_SECONDS / (SECONDS_PER_INSTRUCTION * per_pass))))
    parts = tuple(min(index * count, passes - count) for index in range(-(-passes // count)))
    names = ((PART,) if len(parts) > 1 else ()) + ('flags', 'overflow_count',
                                                   *(name for name, number, _ in ports if number))
    inputs = (((128, 1),) if len(parts) > 1 else ()) + (
        (128, 1), (128, counters), *((128, number, size) for _, number, size in ports if number))
    present = sum(bool(number) for _, number, _ in ports)
    types = (np.int32,) * (len(names) - present) + (np.float32,) * present
    rectangles = tuple((tile, int(leaf.tiles.indices[tile, 0]), int(mask[:, 0].sum()), int(mask[0].sum()))
                       for tile, mask in enumerate(leaf.tiles.valid.reshape(-1, TILE_ROWS, TILE_COLS)))
    tiles = len(rectangles)
    pixels = cameras * height * width
    drawn = passes * frames

    def body(first, flags, counts, cam_pos, cam_mat, geom_pos, geom_mat, light):
        if not model.ngeom:
            light, geom_pos = geom_pos, None
        dense = [nl.ndarray((128, pixels, channels), dtype, buffer=nl.shared_hbm)
                 for channels, dtype in ((1, nl.float32), (1, nl.int32), (3, nl.float32), (3, nl.float32))]
        out_flags = nl.ndarray(flags.shape, nl.int32, buffer=nl.shared_hbm)
        out_counts = nl.ndarray(counts.shape, nl.int32, buffer=nl.shared_hbm)
        # Rows no pack draws keep their flags and counters; the other counters pass through on every row.
        if drawn < 128:
            nisa.dma_copy(dst=out_flags[drawn:], src=flags[drawn:])
            nisa.dma_copy(dst=out_counts[drawn:, column:column+1], src=counts[drawn:, column:column+1])
        if column:
            nisa.dma_copy(dst=out_counts[:, :column], src=counts[:, :column])
        if column + 1 < counters:
            nisa.dma_copy(dst=out_counts[:, column+1:], src=counts[:, column+1:])
        constants = [_conv.shared_constant(value) for value in tables]

        def render(batch):
            start = batch * frames
            current = []
            for source, offset in ((flags, 0), (counts, column)):
                dest = nl.ndarray(shapes[9], nl.int32, buffer=nl.shared_hbm)
                view = source.ap([[source.shape[1], frames], [1, 1]], offset=offset,
                                 scalar_offset=start, indirect_dim=0)
                nisa.dma_copy(dst=dest.reshape(view.shape), src=view)
                current.append(dest)
            def render_camera(camera):
                frame = start * cameras + camera
                static = []
                for table in constants:
                    size = table.size // cameras
                    dest = nl.ndarray(table.shape[1:], nl.float32, buffer=nl.shared_hbm)
                    view = table.ap([[size, 1], [1, size]], scalar_offset=camera, indirect_dim=0)
                    nisa.dma_copy(dst=dest.reshape(view.shape), src=view)
                    static.append(dest)
                packed = []
                for index, source in enumerate((geom_pos, geom_mat, cam_pos, cam_mat, light)):
                    if source is None:
                        packed.append(_conv.shared_constant(padding[index]))
                    else:
                        shape = shapes[8 if index == 4 else index]
                        dest = nl.ndarray(shape, nl.float32, buffer=nl.shared_hbm)
                        stride = source.shape[1] * source.shape[2]
                        if index in (2, 3):
                            poses = source.reshape((128 * cameras, source.shape[2]))
                            view = poses.ap([[source.shape[2], 1], [stride, frames], [1, source.shape[2]]],
                                            scalar_offset=frame, indirect_dim=0)
                        else:
                            view = source.ap([[stride, frames], [1, shape[2] * shape[3]]],
                                             scalar_offset=start, indirect_dim=0)
                        nisa.dma_copy(dst=dest.reshape(view.shape), src=view)
                        packed.append(dest)
                result = image(*packed[:4], *static, packed[4], *current)
                for source, dest in zip(result[4:], current, strict=True):
                    nisa.dma_copy(dst=dest, src=source)
                for source, dest in zip(result[:4], dense, strict=True):
                    channels = source.shape[3]
                    pitch = frames * tiles * channels
                    rows = dest.reshape((128 * cameras * height, width * channels))
                    for tile, origin, high, wide in rectangles:
                        src = source.ap([[TILE_COLS * pitch, high], [tiles * channels, frames],
                                         [pitch, wide], [1, channels]], offset=tile * channels)
                        dst = rows.ap([[width * channels, high], [pixels * channels, frames],
                                       [channels, wide], [1, channels]], offset=origin * channels,
                                      scalar_offset=frame * height, indirect_dim=0)
                        nisa.dma_copy(dst=dst, src=src)

            nl.fori_loop(0, cameras, render_camera, unroll=False)
            for source, dest, offset in ((current[0], out_flags, 0), (current[1], out_counts, column)):
                view = dest.ap([[dest.shape[1], frames], [1, 1]], offset=offset, scalar_offset=start, indirect_dim=0)
                nisa.dma_copy(dst=view, src=source.reshape(view.shape))

        if first is None:
            nl.fori_loop(0, count, render, unroll=False)
        else:
            # Every row of the launch's raster_part holds its first pack; the scalar is read from partition 32
            # as the kernels' other run-time scalars are.
            held = nl.ndarray((128, 1), nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=held, src=first)
            base = nisa.scalar_load(held[32:33, :1])
            nl.fori_loop(0, count, lambda batch: render(base + batch), unroll=False)
        return (*dense, out_flags, out_counts)

    if len(parts) > 1:
        @nki.jit
        def kernel(raster_part, flags, counts, cam_pos, cam_mat, geom_pos=None, geom_mat=None, light=None):
            return body(raster_part, flags, counts, cam_pos, cam_mat, geom_pos, geom_mat, light)
    else:
        @nki.jit
        def kernel(flags, counts, cam_pos, cam_mat, geom_pos=None, geom_mat=None, light=None):
            return body(None, flags, counts, cam_pos, cam_mat, geom_pos, geom_mat, light)

    instructions = dict(leaf.instructions)
    instructions['DMA'] += (len(names) + 4 * tiles + 8 + 2 * int(drawn < 128) + int(len(parts) > 1) +
                            int(column > 0) + int(column + 1 < counters))
    result = _conv.Kernel(leaf.segment, leaf.reads, leaf.writes, 1, instructions, leaf.sbuf_peak, kernel,
                          inputs, types, input_names=names)
    result.passes, result.parts = passes, parts
    return result
