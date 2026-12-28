"""Multisampled lit frame (``Options.samples``): render_msaa_resolve resolves the samples of each pixel.

With ``samples`` set, the lighting step renders its frame once per sample position inside the pixels: the
raster pass and the lighting of the step, on the poses the step renders, with every other selection of the
step (clip planes, lighting inserts and variants). render_msaa_resolve then averages the samples of each pixel
into the published ``raster_rgb``: a covered sample gives its lit colour, an uncovered one black, as the step
publishes a miss. ``raster_depth``, ``raster_geomid`` and ``raster_normal`` stay the pixel-centre images of the
step's raster pass; with texture, the texture step modulates the resolved colour at the pixel centre. The
shadow step keeps its pixel-centre frame. On the host only: on reference, and on sim and trn, where
render_light_step runs its reference on the host (``RenderChain.host``; on trn between the resident passes); on sim
and trn the inserts and variants of the sample frames and the resolve itself launch their kernels
(render_msaa_resolve on tiles of pixels).

``samples`` is an int: 1 one sample at the pixel centre (the step as it is), n > 1 an n-by-n grid of sample
positions per pixel; or (S,2) sample positions (x, y) inside the pixel, right and down from its top-left
corner, in pixels, each in [0, 1).
"""

from dataclasses import replace
from types import MappingProxyType

import numpy as np

from neuron_sim import ops
from neuron_sim.render.core.raster.static import pixels
from neuron_sim.render.wiring import statics, tiles


def table(value):
    """``samples`` as a read-only (S,2) float64 table of sample positions, or None for the pixel centre alone."""
    from neuron_sim.errors import OptionsError

    if isinstance(value, (bool, np.bool_)):
        raise OptionsError('render Options.samples: samples is an integer or (S,2) sample positions')
    if isinstance(value, (int, np.integer)):
        if value < 1:
            raise OptionsError('render Options.samples: samples is at least 1')
        if value == 1:
            return None
        grid = (np.arange(value, dtype=np.float64) + .5) / value
        positions = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    else:
        try:
            positions = np.array(value, dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            raise OptionsError('render Options.samples: samples is an integer or (S,2) sample positions, '
                               f'got {value!r}') from None
        if positions.ndim != 2 or positions.shape[1] != 2 or not len(positions):
            raise OptionsError('render Options.samples: samples positions are (S,2), S at least 1')
        if not ((positions >= 0) & (positions < 1)).all():
            raise OptionsError('render Options.samples: samples positions lie in [0, 1) inside the pixel')
    positions.setflags(write=False)
    return positions


def model(m, position):
    """``m`` whose raster and lighting passes sample the pixels at ``position`` (x, y), with the other
    selections of the step and no multisampling."""
    stat = dict(m.stat)
    chosen = {key: value for key, value in stat.get(statics.KEY, {}).items() if key != 'samples'}
    stat[statics.KEY] = MappingProxyType(chosen)
    sample = replace(m, stat=stat)
    sample.cache('raster.pixels', lambda: pixels(sample, tuple(position)))
    return sample


def run(m, d, positions):
    """Resolved linear RGB (E,C,H,W,3) of the lit frame of ``d`` sampled at ``positions`` (S,2)."""
    m = m.cast(d.dtype)
    raster, lighting = ops.reference('raster'), ops.reference('render_light_step')
    shape = d.raster_depth.shape
    count = len(positions)
    rgb = np.zeros((*shape, count, 3), dtype=d.dtype)
    depth = np.full((*shape, count), -1, dtype=d.dtype)
    geomid = np.full((*shape, count), -1, dtype=np.int32)
    for slot, position in enumerate(positions):
        sample = model(m, position)
        frame = raster(sample, d)
        rgb[..., slot, :] = lighting(sample, frame).raster_rgb
        depth[..., slot] = frame.raster_depth
        geomid[..., slot] = frame.raster_geomid
    # a geom without a material carries the id nmat: the resolve counts only nonnegative material ids
    material = np.append(np.where(m.geom_matid >= 0, m.geom_matid, m.nmat), -1).astype(np.int32)
    resolved = tiles.run('render_msaa_resolve', statics.device(m), d.raster_depth, rgb, geomid >= 0, depth, geomid,
                         material[geomid], np.zeros(3, dtype=d.dtype))
    return resolved.linear_rgb
