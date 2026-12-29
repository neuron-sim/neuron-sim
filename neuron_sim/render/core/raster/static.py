"""Pixel-centre pinhole directions following layout_render, with each camera's calibration (raster_setup.pinhole).

Homogeneous triangle coordinates follow _raster_setup; no source is copied.
"""

import numpy as np

from neuron_sim.runtime.layout_render import BIN_CAPACITY, _hw, ray_geom_mask, screen_tiles
from neuron_sim.render.core.raster_setup.static import ray_pitch
from neuron_sim.render.core.render_mesh import make_render_mesh
from neuron_sim.types import Binding, GeomType

BINDING = Binding(
    segment="raster",
    reads=("geom_xpos", "geom_xmat", "cam_xpos", "cam_xmat", "light_xdir", "flags", "overflow_count"),
    writes=("raster_depth", "raster_geomid", "raster_rgb", "raster_normal", "flags", "overflow_count"),
)


def candidates(m):
    """Tie ranks of flat primitives and independent batches of visible curved geoms."""
    def build():
        mesh = make_render_mesh(m)
        geom = np.concatenate((mesh.tri_geom, mesh.plane_geom))
        order = np.argsort(geom, kind='stable').astype(np.int32)
        rank = np.argsort(order).astype(np.int32)
        kinds = (GeomType.SPHERE, GeomType.ELLIPSOID, GeomType.CAPSULE, GeomType.CYLINDER)
        flat = ~np.isin(m.geom_type[geom], kinds)
        visible = ray_geom_mask(m)
        batches = []
        for kind in kinds:
            ids = np.flatnonzero(visible & (m.geom_type == kind)).astype(np.int32)
            ids.setflags(write=False)
            batches.extend((kind, ids[start:start + BIN_CAPACITY]) for start in range(0, len(ids), BIN_CAPACITY))
        for array in (order, rank, flat):
            array.setflags(write=False)
        return order, rank, flat, tuple(batches)

    return m.cache('raster.candidates', build)


def pixels(m, offset=(.5, .5)):
    """Cached read-only tiled (camera,tile,lane,xyz) unnormalised rays.

    offset is the (x, y) sample position inside each pixel, right and down from its top-left corner, in pixels:
    the pixel centre by default. A calibrated camera's two focal lengths and principal point
    (``layout_render.pinhole``) set the per-axis pitch and the optical centre.
    """
    offset = (float(offset[0]), float(offset[1]))

    def build():
        height, width = _hw(m)
        tiles = screen_tiles(height, width)
        pitch, centre = ray_pitch(m)
        row = (tiles.indices // max(width, 1)).astype(m.dtype)
        col = (tiles.indices % max(width, 1)).astype(m.dtype)
        directions = np.empty((m.ncam, *row.shape, 3), dtype=m.dtype)
        directions[..., 0] = (col + offset[0] - centre[:, None, None, 0]) * pitch[:, None, None, 0]
        directions[..., 1] = (centre[:, None, None, 1] - row - offset[1]) * pitch[:, None, None, 1]
        directions[..., 2] = -1
        directions.setflags(write=False)
        for array in tiles:
            array.setflags(write=False)
        return tiles, directions

    return m.cache("raster.pixels" if offset == (.5, .5) else ("raster.pixels", offset), build)


def check_supported(m):
    """This pass supplies opaque, untextured pinhole images only."""
    if np.any((m.geom_rgba[:, 3] > 0) & (m.geom_rgba[:, 3] < 1)):
        raise NotImplementedError("raster: transparency is unsupported")
    if np.any(m.mat_rgba[:, 3] != 1):
        raise NotImplementedError("raster: material transparency is unsupported")
    if np.any(m.cam_projection != 0):
        raise NotImplementedError("raster: orthographic cameras are unsupported")
