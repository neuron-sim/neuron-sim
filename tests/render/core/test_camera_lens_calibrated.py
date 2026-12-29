"""Calibrated cameras (MJCF ``sensorsize`` with ``focalpixel`` and ``principalpixel``) in the camera lens model.

``camera_lens`` (the path tracer's primary rays, ``sim.query('camera_lens')``) used to image every pinhole with the
one focal length ``height / (2 tan(fovy / 2))`` and the axis at the image centre, and refused a calibrated camera
with two focal lengths or an off-centre principal point. It now takes the raster's camera
(``layout_render.pinhole``). Checked here against MuJoCo's frustum (``test_raster.frustum``, from ``cam_intrinsic``
and ``cam_sensorsize`` directly): the ray of every pixel, the projection of world points, the closed sensor edges
around an off-centre axis, the kernel against the reference, and the temporal reprojection's camera.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.render.core.camera_lens import host
from neuron_sim.render.core.camera_lens import reference as camera_lens
from tests.render.core.test_raster import frustum
from tests.render.core.test_raster_calibrated_camera import cameras_scene

LIMIT = 16 * np.finfo(np.float32).eps


def local_rays(model, cam, pixels):
    """Unit camera-frame rays through ``pixels`` (column, row; pixel centres integer) from MuJoCo's frustum (a
    fovy camera's: ``tan(fovy / 2)`` above and below the centre, square pixels)."""
    width, height = model.cam_resolution[cam]
    if np.any(model.cam_sensorsize[cam]):
        left, right, bottom, top = frustum(model, cam)
    else:
        top = np.tan(np.deg2rad(float(model.cam_fovy[cam])) / 2)
        left, right, bottom = -top * width / height, top * width / height, -top
    pixels = np.asarray(pixels, np.float64)
    local = np.stack((left + (pixels[..., 0] + .5) / width * (right - left),
                      top + (pixels[..., 1] + .5) / height * (bottom - top), -np.ones(pixels.shape[:-1])), axis=-1)
    return local / np.linalg.norm(local, axis=-1, keepdims=True)


def world(data, cam, local):
    """``local`` (env, ..., 3) camera-frame vectors in the world frame of each environment's camera ``cam``."""
    rotation = data.cam_xmat[:, cam].astype(np.float64)
    return np.einsum('eij,e...j->e...i', rotation, local)


def close(actual, expected, dtype):
    limit = 16 * np.finfo(dtype).eps
    assert np.all(abs(actual - expected) <= limit * (abs(expected) + 1))


def test_cameras_take_the_calibration():
    """A fovy camera keeps its one focal length and centred axis (``focal_y`` and ``centre`` unset, so its kernels
    and their cache keys are the ones it had); the calibrated cameras get MuJoCo's focal lengths and axis."""
    model, _ = cameras_scene(np.float64)
    square, two, offset = host.cameras(model)
    assert square == host.Camera(19, 9, 9 / (2 * np.tan(np.deg2rad(50) / 2)), 0.)
    assert square.focals == (square.focal, square.focal) and square.principal == (9, 4)
    np.testing.assert_allclose((*two.focals, *two.principal), (7, 11, 9, 4), rtol=1e-6)
    # principalpixel="2.5 -1.75" moves the image by minus it: the axis is at column 9 - 2.5, row 4 + 1.75.
    np.testing.assert_allclose((*offset.focals, *offset.principal), (13, 8, 6.5, 5.75), rtol=1e-6)
    fisheye = host.cameras(model, {2: host.Lens('fisheye', .75)})[2]
    assert fisheye == host.Camera(19, 9, .75 * 9 / 2, .75)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_every_pixel_ray_is_the_frustum_ray(dtype):
    """The ray of every pixel centre of every camera is the ray through MuJoCo's frustum at that pixel."""
    model, data = cameras_scene(dtype)
    rows, cols = np.indices((9, 19))
    pixels = np.stack((cols, rows), axis=-1).reshape(-1, 2)
    query = camera_lens.rays(model, data, np.broadcast_to(pixels, (data.nenv, 3, len(pixels), 2)).astype(dtype))
    assert query.valid.all()
    for cam in range(3):
        close(query.ray_vec[:, cam], world(data, cam, np.broadcast_to(local_rays(model, cam, pixels),
                                                                     (data.nenv, len(pixels), 3))), dtype)
        np.testing.assert_array_equal(query.ray_pnt[:, cam], np.broadcast_to(data.cam_xpos[:, cam, None],
                                                                              query.ray_pnt[:, cam].shape))


def edge_samples(dtype):
    """Pixel samples on and just past the four closed sensor edges, and inside; with the expected validity."""
    below, above = np.nextafter(dtype(-.5), dtype(-1)), np.nextafter(dtype(18.5), dtype(19))
    top, bottom = np.nextafter(dtype(-.5), dtype(-1)), np.nextafter(dtype(8.5), dtype(9))
    samples = [(-.5, 4), (18.5, 4), (9, -.5), (9, 8.5), (-.5, -.5), (18.5, 8.5), (3.25, 6.75),
               (below, 4), (above, 4), (9, top), (9, bottom)]
    return np.array(samples, dtype), np.array([True] * 7 + [False] * 4)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_project_inverts_the_rays_up_to_the_closed_edges(dtype):
    """World points on the rays of pixel samples project back to the samples, on the closed sensor rectangle of an
    off-centre axis and just past its edges (invalid, zero pixels), for both directions of the lens."""
    model, data = cameras_scene(dtype, nenv=1)
    rng = np.random.default_rng(73)
    samples, inside = edge_samples(dtype)
    samples = np.concatenate((samples, rng.uniform([-.5, -.5], [18.5, 8.5], (40, 2)).astype(dtype)))
    inside = np.concatenate((inside, np.ones(40, bool)))
    pixels = np.broadcast_to(samples, (1, 3, len(samples), 2))
    query = camera_lens.rays(model, data, pixels)
    np.testing.assert_array_equal(query.valid, np.broadcast_to(inside, query.valid.shape))
    assert not query.ray_vec[~query.valid].any()
    depth = rng.uniform(.5, 4, (1, 3, len(samples), 1))
    points = np.empty((1, 3, len(samples), 3), dtype)
    for cam in range(3):
        rays = world(data, cam, local_rays(model, cam, samples)[None])
        points[:, cam] = data.cam_xpos[:, cam, None] + depth[:, cam] * rays
    projected = camera_lens.project(model, data, points)
    # A point on a ray through an edge itself may round either way; the others are in or out by a margin.
    usable = np.minimum(np.abs(samples + .5), np.abs(samples - [18.5, 8.5])).min(-1) > 1e-3
    np.testing.assert_array_equal(projected.valid[..., usable], np.broadcast_to(inside[usable], (1, 3, usable.sum())))
    close(projected.pixels[..., inside & usable, :], pixels[..., inside & usable, :], np.float32)
    assert not projected.pixels[~projected.valid].any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_project_off_the_sensor(dtype):
    """Past each edge of the off-centre camera's sensor and behind it: invalid, zero pixels; two points inside
    project onto their pixels."""
    model, data = cameras_scene(dtype, nenv=1)
    samples = np.array([[-1, 4], [19.25, 4], [9, -1.5], [9, 10], [4, 4], [-.25, 4]], np.float64)
    rays = world(data, 2, local_rays(model, 2, samples)[None])
    points = data.cam_xpos[:, 2, None] + 2 * rays
    points = np.concatenate((points, data.cam_xpos[:, 2, None] - 2 * rays[:, :1]), axis=1)
    inputs = np.zeros((1, 3, len(points[0]), 3), dtype)
    inputs[:, 2] = points
    projected = camera_lens.project(model, data, inputs)
    np.testing.assert_array_equal(projected.valid[0, 2], [False, False, False, False, True, True, False])
    close(projected.pixels[0, 2, 4:6], samples[4:6], np.float32)
    assert not projected.pixels[0, 2, ~projected.valid[0, 2]].any()


def kernel_samples(model, data, count, seed):
    """Random pixel samples (some off the image) away from the edges, and world points on their rays."""
    rng = np.random.default_rng(seed)
    samples = rng.uniform([-3, -3], [21, 11], (2 * count, 2))
    edges = np.minimum(np.abs(samples + .5), np.abs(samples - [18.5, 8.5])).min(-1)
    samples = samples[edges > 1e-2][:count]
    assert len(samples) == count
    depth = rng.uniform(.5, 4, (len(samples), 1))
    points = np.empty((data.nenv, 3, len(samples), 3))
    for cam in range(3):
        points[:, cam] = data.cam_xpos[:, cam, None] + depth * world(data, cam, local_rays(model, cam, samples)[None]
                                                                     .repeat(data.nenv, 0))
    inside = np.all((samples >= -.5) & (samples <= [18.5, 8.5]), axis=-1)
    pixels = np.broadcast_to(samples, (data.nenv, 3, len(samples), 2)).astype(np.float32)
    return pixels, points.astype(np.float32), np.broadcast_to(inside, (data.nenv, 3, len(samples)))


def check(actual, expected):
    ratio = abs(actual.astype(float) - expected) / (LIMIT * (1 + abs(expected)))
    assert np.max(ratio) <= 1


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 130])
def test_kernel_against_the_reference(count):
    """The kernel's rays and projections of the calibrated cameras (with the fovy camera next to them) are the
    reference's, and the validity is the frustum's."""
    from neuron_sim.render.core.camera_lens import kernel
    from tests.support import kernel_contract_checks as _testing

    model, data = cameras_scene(np.float32, nenv=2)
    pixels, points, inside = kernel_samples(model, data, count, 211)
    expected_rays = camera_lens.rays(model, data, pixels)
    expected_pixels = camera_lens.project(model, data, points)
    with _testing.simulator_only():
        rays = kernel.rays(model, data, pixels)
        projected = kernel.project(model, data, points)
    np.testing.assert_array_equal(rays.valid, inside)
    np.testing.assert_array_equal(rays.valid, expected_rays.valid)
    check(rays.ray_vec, expected_rays.ray_vec)
    check(rays.ray_pnt, expected_rays.ray_pnt)
    np.testing.assert_array_equal(projected.valid, inside)
    np.testing.assert_array_equal(projected.valid, expected_pixels.valid)
    check(projected.pixels, expected_pixels.pixels)
    check(projected.pixels[projected.valid], pixels[projected.valid])
    assert not projected.pixels[~projected.valid].any() and not rays.ray_vec[~rays.valid].any()


@pytest.mark.simulator
def test_kernel_closed_edges():
    """The kernel keeps the closed sensor edges of an off-centre axis as the reference does."""
    from neuron_sim.render.core.camera_lens import kernel
    from tests.support import kernel_contract_checks as _testing

    model, data = cameras_scene(np.float32, nenv=1)
    samples, inside = edge_samples(np.float32)
    pixels = np.broadcast_to(samples, (1, 3, len(samples), 2))
    with _testing.simulator_only():
        rays = kernel.rays(model, data, pixels)
    np.testing.assert_array_equal(rays.valid, np.broadcast_to(inside, rays.valid.shape))
    check(rays.ray_vec, camera_lens.rays(model, data, pixels).ray_vec)


def test_temporal_reprojection_takes_the_calibration():
    """The path tracer hands ``reproject`` each calibrated camera's (fx, fy, column, row), and ``reproject``
    projects with it: a camera that moved back by 2 at depth 2 sees pixel ``p`` at ``axis + (p - axis) / 2``,
    about its off-centre axis (no ties: the axis is at column 6.5, row 5.75)."""
    from neuron_sim.render.pathtrace.pathtrace.host import _focal
    from neuron_sim.render.pathtrace.pathtrace_denoise.reference import reproject

    model, _ = cameras_scene(np.float64)
    focal = _focal(model, SimpleNamespace(lenses={}))
    assert focal[0] == host.cameras(model)[0].focal
    np.testing.assert_allclose(focal[1:], [(7, 11, 9, 4), (13, 8, 6.5, 5.75)], rtol=1e-6)
    assert _focal(model, SimpleNamespace(lenses={2: host.Lens('fisheye', 1)}))[2] is None
    height, width = 9, 19
    depth = np.full((1, 1, height, width), 2.)
    segmentation = np.zeros(depth.shape, np.int32)
    previous = dict(depth=np.full(depth.shape, 4.), segmentation=segmentation, cam_xpos=np.array([[[0, 0, 2.]]]),
                    cam_xmat=np.eye(3)[None, None])
    index = reproject(depth, segmentation, previous, np.zeros((1, 1, 3)), np.eye(3)[None, None], (focal[2],),
                      tolerance=.01)
    rows, cols = np.indices((height, width))
    col, row = np.rint(6.5 + (cols - 6.5) / 2), np.rint(5.75 + (rows - 5.75) / 2)
    np.testing.assert_array_equal(index[0, 0], (row * width + col).astype(np.int64))
    centred = reproject(depth, segmentation, previous, np.zeros((1, 1, 3)), np.eye(3)[None, None], (13.,),
                        tolerance=.01)
    assert np.any(centred != index)
