"""Shared raster tile directions and per-axis ray pitches; the camera calibration is layout_render.pinhole.

References: homogeneous triangle coordinates and the reference camera_rays; no source
is copied. Corners bound pixel centres, including partially filled edge tiles.
"""

from typing import NamedTuple

import numpy as np

from neuron_sim.runtime.layout_render import _hw, calibrated, pinhole, screen_tiles


class RasterTiles(NamedTuple):
    corners: np.ndarray
    centers: np.ndarray


def require_square(feature, cam_fovy, cam_resolution, cam_intrinsic, cam_sensorsize, ids=None):
    """Raise ``UnsupportedModelError`` for a camera that ``feature``, which images by ``fovy`` alone, would misplace.

    That is a calibrated camera whose two focal lengths differ (relative 1e-5) or whose principal point is off
    the image centre (1e-3 pixels); the message names the cameras (``ids``, default their positions in the
    arrays) and their ``(fx, fy, cx, cy)``.
    """
    lens = pinhole(cam_fovy, cam_resolution, cam_intrinsic, cam_sensorsize)
    resolution = np.asarray(cam_resolution, np.float64).reshape(-1, 2)
    square = np.abs(lens[:, 0] - lens[:, 1]) <= 1e-5 * np.maximum(lens[:, 0], lens[:, 1])
    centred = np.all(np.abs(lens[:, 2:] - resolution / 2) <= 1e-3, axis=-1)
    bad = np.flatnonzero(~(square & centred))
    ids = np.arange(len(lens)) if ids is None else np.asarray(ids)
    if len(bad):
        from neuron_sim.errors import UnsupportedModelError

        cameras = '; '.join(f'camera {ids[cam]}: fx, fy, cx, cy = '
                            f'{", ".join(f"{value:.6g}" for value in lens[cam])}' for cam in bad)
        raise UnsupportedModelError(f'{feature} images every camera with square pixels and the principal point at '
                                    f'the image centre (from fovy); {cameras}. The raster camera (camera.render(), '
                                    f'the batch camera) supports these calibrations')


def ray_pitch(m):
    """(ncam,2) camera-space ray step per pixel (column, row) at unit depth and (ncam,2) optical (column, row).

    Both in ``m.dtype``. A camera without a sensor size keeps the one pitch ``2 tan(fovy / 2) / height`` in
    the model precision for both axes; a calibrated camera takes ``1 / fx`` and ``1 / fy`` of :func:`pinhole`.
    """
    height, _ = _hw(m)
    lens = pinhole(m.cam_fovy, m.cam_resolution, m.cam_intrinsic, m.cam_sensorsize)
    square = (2 * np.tan(np.deg2rad(m.cam_fovy) / 2) / max(height, 1)).astype(m.dtype)
    pitch = np.repeat(square[:, None], 2, axis=1)
    sensor = calibrated(m.cam_sensorsize)
    pitch[sensor] = 1 / lens[sensor, :2]
    return pitch, lens[:, 2:].astype(m.dtype)


def make_raster_tiles(m):
    """Cached read-only (ncam,ntile,4,3) corners and (ncam,ntile,3) centres.

    All directions are unnormalised (x,y,-1). Tile order is screen_tiles order. Pixel ``(row, col)`` edges
    map to ``x = (col - cx) * pitch_x``, ``y = (cy - row) * pitch_y`` of :func:`ray_pitch`.
    """
    def build():
        height, width = _hw(m)
        tiles = screen_tiles(height, width)
        indices = tiles.indices
        row = np.where(tiles.valid, indices // max(width, 1), height)
        col = np.where(tiles.valid, indices % max(width, 1), width)
        top, left = row.min(axis=1), col.min(axis=1)
        bottom = np.where(tiles.valid, row, -1).max(axis=1) + 1
        right = np.where(tiles.valid, col, -1).max(axis=1) + 1
        rows = np.stack((top, top, bottom, bottom), axis=-1)
        cols = np.stack((left, right, right, left), axis=-1)
        pitch, centre = ray_pitch(m)

        def directions(rows, cols):
            result = np.empty((m.ncam, *rows.shape, 3), dtype=m.dtype)
            result[..., 0] = (cols - centre[:, None, None, 0]) * pitch[:, None, None, 0]
            result[..., 1] = (centre[:, None, None, 1] - rows) * pitch[:, None, None, 1]
            result[..., 2] = -1
            result.setflags(write=False)
            return result

        corners = directions(rows, cols)
        centers = directions(tiles.centers[:, :1], tiles.centers[:, 1:])[:, :, 0]
        return RasterTiles(corners, centers)

    return m.cache("raster_setup.tiles", build)
