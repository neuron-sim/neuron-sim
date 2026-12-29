"""Host layouts only. Raster depth is axial (-camera Z), normals are world-space.

A frame has C-order index env * ncam + cam. A bin overflow keeps the
nearest BIN_CAPACITY entries and records RASTER_OVERFLOW / raster_overflow. Bins hold only the
primitives the pixel stage draws (raster_setup.static.drawn_primitives): the tessellation
triangles of curved geoms are neither binned nor counted.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from neuron_sim.runtime.layout import FieldSpec, tile_shape

DEFAULT_NRAY = 0
RENDER_SEGMENTS = 16
RAY_LANES = 128
HFIELD_MAX_DDA_STEPS = 128
RAY_MISS_T = np.finfo(np.float32).max
TILE_ROWS, TILE_COLS = 8, 16
BIN_CAPACITY = 128
FLAG_BITS = {"RASTER_OVERFLOW": 24}
COUNTERS = ["raster_overflow"]


def _hw(model):
    if not model.ncam:
        return 0, 0
    resolution = model.cam_resolution
    if np.any(resolution != resolution[0]) or np.any(resolution[0] <= 0):
        raise ValueError("cam_resolution must be positive and identical for all cameras")
    width, height = resolution[0]
    return int(height), int(width)


def check_supported(model):
    _hw(model)


def _field(name, shape, kind="real", zero=0):
    def initial(mjm, source, model):
        return np.broadcast_to(np.int32(zero) if kind == "int" else model.dtype.type(zero),
                               tile_shape(spec, model, 1)[2:])

    spec = FieldSpec(name, shape, kind, name.split("_")[0], initial, zero=zero)
    return spec


_IMAGE = ("ncam", lambda model: _hw(model)[0], lambda model: _hw(model)[1])
FIELDS = (
    _field("ray_pnt", (DEFAULT_NRAY, 3)), _field("ray_vec", (DEFAULT_NRAY, 3)),
    _field("ray_dist", (DEFAULT_NRAY,), zero=-1), _field("ray_geomid", (DEFAULT_NRAY,), "int", -1),
    _field("raster_depth", _IMAGE, zero=-1), _field("raster_geomid", _IMAGE, "int", -1),
    _field("raster_rgb", (*_IMAGE, 3)), _field("raster_normal", (*_IMAGE, 3)),
)


def calibrated(cam_sensorsize):
    """(ncam,) True for a camera with a physical sensor size (MJCF ``sensorsize`` with ``focal``/``focalpixel``)."""
    size = np.asarray(cam_sensorsize).reshape(-1, 2)
    return np.all(size != 0, axis=-1)


def pinhole(cam_fovy, cam_resolution, cam_intrinsic, cam_sensorsize):
    """(ncam,4) float64 pinhole ``(fx, fy, cx, cy)`` in pixels, as MuJoCo's renderer images each camera.

    ``cx, cy`` is the (column, row) of the optical axis, measured from the top-left image corner. A camera
    without a sensor size has square pixels of focal length ``height / (2 tan(fovy / 2))`` and the optical
    axis at the image centre. A calibrated camera takes its focal lengths ``cam_intrinsic[:2]`` and principal
    offset ``cam_intrinsic[2:]`` (lengths on the sensor) in units of its pixel size ``sensorsize / resolution``;
    the offset moves the image content by ``-(px, py)`` pixels, as in MuJoCo's renderer. MuJoCo's
    ``camprojection`` sensor, like this package's, uses the focal lengths with the axis at the image centre.
    """
    fovy = np.asarray(cam_fovy, np.float64).reshape(-1)
    resolution = np.asarray(cam_resolution, np.float64).reshape(-1, 2)
    intrinsic = np.asarray(cam_intrinsic, np.float64).reshape(-1, 4)
    size = np.asarray(cam_sensorsize, np.float64).reshape(-1, 2)
    width, height = resolution[:, 0], resolution[:, 1]
    lens = np.empty((len(fovy), 4))
    lens[:, 0] = lens[:, 1] = height / (2 * np.tan(np.deg2rad(fovy) / 2))
    lens[:, 2], lens[:, 3] = width / 2, height / 2
    sensor = calibrated(size)
    pixel = resolution[sensor] / size[sensor]
    lens[sensor, :2] = intrinsic[sensor, :2] * pixel
    lens[sensor, 2:] -= intrinsic[sensor, 2:] * pixel
    return lens


def pixel_dir(model, cam):
    """Read-only (H,W,3) unit directions; minus their Z is the axial depth factor.

    A calibrated camera takes its two focal lengths and principal point (:func:`pinhole`).
    """
    def build():
        height, width = _hw(model)
        pitch = 2 * np.tan(np.deg2rad(float(model.cam_fovy[cam])) / 2) / height
        pitch_x = pitch_y = pitch
        centre_x, centre_y = width / 2, height / 2
        if calibrated(model.cam_sensorsize)[cam]:
            fx, fy, centre_x, centre_y = pinhole(model.cam_fovy, model.cam_resolution, model.cam_intrinsic,
                                                 model.cam_sensorsize)[cam]
            pitch_x, pitch_y = 1 / fx, 1 / fy
        local = np.empty((height, width, 3))
        local[..., 0] = (np.arange(width) + 0.5 - centre_x) * pitch_x
        local[..., 1] = (centre_y - np.arange(height)[:, None] - 0.5) * pitch_y
        local[..., 2] = -1
        directions = (local / np.linalg.norm(local, axis=-1, keepdims=True)).astype(model.dtype)
        directions.setflags(write=False)
        return directions

    return model.cache(("render.pixel_dir", cam), build)


def camera_rays(m, cam_xpos, cam_xmat):
    """Return one origin per frame (...,ncam,3) and unit directions (...,ncam,H,W,3)."""
    height, width = _hw(m)
    directions = np.empty((*cam_xpos.shape[:-1], height, width, 3), dtype=cam_xmat.dtype)
    for cam in range(m.ncam):
        rotation = cam_xmat[..., cam, :, :]
        directions[..., cam, :, :, :] = np.einsum('...ij,hwj->...hwi', rotation, pixel_dir(m, cam))
    return cam_xpos, directions


@dataclass(frozen=True)
class RayOptions:
    flg_static: bool = True
    bodyexclude: int | tuple[int, ...] = -1
    geomgroup: tuple[int, ...] | None = None


def ray_geom_mask(m, options=RayOptions()):
    keep = (m.geom_matid != -1) | (m.geom_rgba[:, 3] != 0)
    keep &= ~np.isin(m.geom_bodyid, options.bodyexclude)
    if not options.flg_static:
        keep &= m.body_weldid[m.geom_bodyid] != 0
    if options.geomgroup is not None and len(options.geomgroup):
        groups = np.asarray(options.geomgroup, dtype=bool)
        if groups.shape != (6,):
            raise ValueError("geomgroup must contain six group flags")
        keep &= groups[np.clip(m.geom_group, 0, 5)]
    return keep


class RayTile(NamedTuple):
    env: int
    start: int
    pnt: np.ndarray
    vec: np.ndarray
    valid: np.ndarray
    dist: np.ndarray
    geomid: np.ndarray


def ray_tiles(ray_pnt, ray_vec):
    """Use the actual input width; index poses by tile.env and broadcast over lanes."""
    if ray_pnt.ndim != 3 or ray_pnt.shape != ray_vec.shape or ray_pnt.shape[-1] != 3:
        raise ValueError("ray inputs must both have shape (nenv,nray,3)")
    nenv, nray, _ = ray_pnt.shape
    for env in range(nenv):
        for start in range(0, nray, RAY_LANES):
            count = min(nray - start, RAY_LANES)
            padding = ((0, RAY_LANES - count), (0, 0))
            yield RayTile(env, start, np.pad(ray_pnt[env, start:start + count], padding),
                          np.pad(ray_vec[env, start:start + count], padding), np.arange(RAY_LANES) < count,
                          np.full(RAY_LANES, -1, dtype=ray_vec.dtype), np.full(RAY_LANES, -1, dtype=np.int32))


class ScreenTiles(NamedTuple):
    indices: np.ndarray
    valid: np.ndarray
    centers: np.ndarray


def screen_tiles(height, width, rows=TILE_ROWS, cols=TILE_COLS):
    """Row-major (tile,lane) flat pixel indices (-1 outside); centers in edge-based (row,col)."""
    if min(height, width) < 0 or min(rows, cols) <= 0:
        raise ValueError("invalid screen or tile size")
    top, left = np.meshgrid(np.arange(0, height, rows), np.arange(0, width, cols), indexing="ij")
    top, left = top.reshape(-1, 1), left.reshape(-1, 1)
    lane = np.arange(rows * cols)
    row, col = top + lane // cols, left + lane % cols
    valid = (row < height) & (col < width)
    centers = np.column_stack((top + np.minimum(rows, height - top) / 2,
                               left + np.minimum(cols, width - left) / 2))
    return ScreenTiles(np.where(valid, row * width + col, -1), valid, centers)


def sbuf_bytes_ray(m, nray):
    """One padded tile: 2 xyz, dist, id, valid per lane; one shared 12-word pose per geom."""
    if nray < 0:
        raise ValueError("negative ray count")
    return 4 * (9 * RAY_LANES + 12 * m.ngeom) if nray else 0


def sbuf_bytes_raster(m):
    """One tile: pixel index/valid, local xyz, 8 output words per lane, center pair,
    one camera pose, geom poses and (id,depth) bin entries. Logical 4-byte words,
    excluding kernel temporaries and alignment; not a hardware peak measurement.
    """
    return 4 * (13 * TILE_ROWS * TILE_COLS + 2 + 12 + 12 * m.ngeom + 2 * BIN_CAPACITY) if m.ncam else 0
