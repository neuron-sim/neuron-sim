"""Independent world-space intersections, analytic images and MuJoCo C checks.

Then humanoid pixel-centre rays replayed against individual C geoms and the full frame, whole-frame raster
ownership across cameras, environments and reused frames, two crossing single-face meshes viewed in one
8-by-16 tile, a fixed cylinder competing with a moving plane on cap and side pixel rays, an ellipsoid that
alone rotates between two otherwise identical frames, full-frame kernel comparisons, including winners not
represented by the retained bucket, and whole-frame ownership through the fused raster kernel.
"""

import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.render.core.raster import reference
from neuron_sim.render.core.raster import reference as raster
from neuron_sim.render.core.ray import reference as ray
from neuron_sim.runtime import loader
from neuron_sim.runtime.flags import counter_index
from neuron_sim.types import GeomType
from tests.primitives.test_ray_prim import compare
from tests.support import fixtures as testing

DTYPES = [np.float32, np.float64]
OUTPUTS = ('raster_depth', 'raster_geomid', 'raster_rgb', 'raster_normal')


@pytest.fixture(name='raster')
def reference_raster():
    from neuron_sim.render.core.raster import reference as raster
    return raster


def scene(world, dtype, nenv=1):
    mjm = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody>{world}</worldbody></mujoco>')
    return loaded(mjm, dtype, nenv)


def loaded(mjm, dtype, nenv):
    sources = testing.staged(mjm, testing.states(mjm, nenv, seed=0), 'mj_forward')
    model = loader.put_model(mjm).cast(dtype)
    return mjm, sources, model, loader.put_data(mjm, sources, model, dtype)


def check(actual, expected, dtype):
    testing.assert_fields({'raster_depth': np.asarray(actual)},
                          {'raster_depth': np.asarray(expected, dtype=np.float64)}, 'raster', dtype=dtype)


def compare_images(actual, expected, dtype):
    for name in OUTPUTS:
        if name == 'raster_geomid':
            testing.assert_fields({name: getattr(actual, name)}, {name: expected[name]}, 'raster', dtype=dtype)
        else:
            check(getattr(actual, name), expected[name], dtype)


def frustum(m, cam):
    """Left, right, bottom, top of a calibrated camera's image at unit distance, as MuJoCo's renderer sets them.

    From ``cam_intrinsic`` (focal lengths and principal point on the sensor) and ``cam_sensorsize``, all lengths:
    the sensor rectangle shifted by the principal point and divided by the focal length of its axis. The image
    content moves by minus the principal point (checked against MuJoCo's renderer in
    tests/render/core/test_raster_calibrated_camera.py).
    """
    fx, fy, px, py = m.cam_intrinsic[cam].astype(np.float64)
    width, height = m.cam_sensorsize[cam].astype(np.float64)
    return (px - width / 2) / fx, (px + width / 2) / fx, (-py - height / 2) / fy, (-py + height / 2) / fy


def exhaustive(m, d, triangle_only=False):
    """No bins/coefficients: intersect world-space face planes and test edges.

    All primitives are visited, including infinite planes. Use double precision
    for the independent reference; input poses retain their original rounding.
    """
    from neuron_sim.render.core.render_mesh import make_render_mesh
    mesh = make_render_mesh(m.cast(np.float64) if triangle_only else m)
    height, width = d.raster_depth.shape[-2:]
    rows, cols = np.indices((height, width), dtype=np.float64)
    pitch = 2 * np.tan(np.deg2rad(m.cam_fovy.astype(np.float64)) / 2) / height
    local = np.empty((m.ncam, height, width, 3))
    local[..., 0] = (cols + .5 - width / 2) * pitch[:, None, None]
    local[..., 1] = (height / 2 - rows - .5) * pitch[:, None, None]
    local[..., 2] = -1
    for cam in np.flatnonzero(np.all(m.cam_sensorsize != 0, axis=-1)):
        left, right, bottom, top = frustum(m, cam)
        local[cam, ..., 0] = left + (cols + .5) / width * (right - left)
        local[cam, ..., 1] = top - (rows + .5) / height * (top - bottom)
    direction = np.einsum('ecij,chwj->echwi', d.cam_xmat.astype(np.float64), local)
    origin = d.cam_xpos.astype(np.float64)[:, :, None, None]
    shape = d.raster_depth.shape
    best = np.full(shape, np.inf)
    geomid = np.full(shape, -1, dtype=np.int32)
    normal = np.zeros((*shape, 3))
    curved = {int(kind) for kind in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                                     mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER)}
    for primitive, geom in enumerate(np.concatenate((mesh.tri_geom, mesh.plane_geom))):
        if not triangle_only and m.geom_type[geom] in curved:
            continue
        rotation = d.geom_xmat[:, geom].astype(np.float64)
        position = d.geom_xpos[:, geom].astype(np.float64)
        if primitive < mesh.ntri:
            vertices = np.einsum('eij,vj->evi', rotation, mesh.tri_vert[primitive].astype(np.float64))
            vertices += position[:, None]
            face = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
            length = np.linalg.norm(face, axis=-1, keepdims=True)
            face = np.divide(face, length, out=np.zeros_like(face), where=length > 0)
            point = vertices[:, 0]
        else:
            face, point = rotation[..., 2], position
        denominator = np.sum(direction * face[:, None, None, None], axis=-1)
        numerator = np.sum((point[:, None, None, None] - origin) * face[:, None, None, None], axis=-1)
        distance = np.divide(numerator, denominator, out=np.full(shape, np.inf), where=denominator < 0)
        hit = (denominator < 0) & (distance > 0) & np.isfinite(distance)
        if primitive < mesh.ntri:
            intersection = origin + np.where(hit, distance, 0)[..., None] * direction
            for edge in range(3):
                start = vertices[:, edge, None, None, None]
                delta = (vertices[:, (edge + 1) % 3] - vertices[:, edge])[:, None, None, None]
                hit &= np.sum(np.cross(delta, intersection - start) * face[:, None, None, None], axis=-1) >= 0
        update = hit & ((distance < best) | ((distance == best) & (geom < geomid)))
        best = np.where(update, distance, best)
        geomid = np.where(update, geom, geomid)
        normal = np.where(update[..., None], face[:, None, None, None], normal)
    for geom, kind in enumerate(m.geom_type):
        if triangle_only or kind not in curved or (m.geom_rgba[geom, 3] == 0 and m.geom_matid[geom] < 0):
            continue
        for index in np.ndindex(shape):
            env, cam = index[:2]
            face = np.zeros(3)
            distance = mujoco.mju_rayGeom(d.geom_xpos[env, geom], d.geom_xmat[env, geom].ravel(),
                                          m.geom_size[geom], d.cam_xpos[env, cam], direction[index], kind, face)
            if distance >= 0 and (distance < best[index] or (distance == best[index] and geom < geomid[index])):
                best[index], geomid[index], normal[index] = distance, geom, face
    hit = geomid >= 0
    light = -d.light_xdir[:, :1] if m.nlight else d.cam_xmat[..., :, 2]
    shade = .3 + .7 * np.maximum(0, np.sum(normal * light[:, :, None, None], axis=-1))
    rgb = m.geom_rgba[np.maximum(geomid, 0), :3] * shade[..., None] if m.ngeom else np.zeros_like(normal)
    return dict(raster_depth=np.where(hit, best, -1), raster_geomid=geomid,
                raster_normal=normal, raster_rgb=np.where(hit[..., None], rgb, 0))


def check_ray_run(m, d, result):
    from neuron_sim.runtime.layout_render import camera_rays
    from neuron_sim.render.core.ray import reference as ray
    origins, directions = camera_rays(m, d.cam_xpos, d.cam_xmat)
    origins = np.broadcast_to(origins[:, :, None, None], directions.shape)
    traced = ray.run(m, d.replace(ray_pnt=origins.reshape(d.nenv, -1, 3).copy(),
                                 ray_vec=directions.reshape(d.nenv, -1, 3).copy()))
    np.testing.assert_array_equal(traced.ray_geomid.reshape(result.raster_geomid.shape), result.raster_geomid)


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('light', ['', '<light pos="0 0 4" dir="0 0 -1"/>',
                                 '<light dir="1 0 0"/><light dir="0 0 -1"/>'])
def test_boxes_plane_misses_lighting_partial_tiles(raster, dtype, light):
    from neuron_sim.render.core.raster_setup import reference as _raster_setup
    _, _, model, data = scene(light + '<geom type="box" size=".4 .4 .1" pos="0 0 1" rgba=".2 .4 .8 1"/>'
                              '<geom type="box" size=".8 .8 .1" rgba=".7 .1 .2 1"/>'
                              '<camera pos="0 0 3" resolution="19 11"/>', dtype)
    result = raster.run(model, data)
    compare_images(result, exhaustive(model, data), dtype)
    assert np.any(result.raster_geomid == -1)
    assert np.any(result.raster_geomid == 0) and np.any(result.raster_geomid == 1)
    check(result.raster_depth[0, 0, 5, 9], 1.9, dtype)
    check_ray_run(model, data, result)
    bins = raw_bins(model, data)
    assert not np.any(bins.overflow)
    with patch.object(_raster_setup, 'bin', return_value=bins._replace(indices=bins.indices[..., ::-1])):
        reordered = raster.run(model, data)
    for name in OUTPUTS:
        np.testing.assert_array_equal(getattr(result, name), getattr(reordered, name))


@pytest.mark.parametrize('dtype', DTYPES)
def test_infinite_plane_and_empty_scene(raster, dtype):
    for geom in ['', '<geom type="plane" size="0 0 .1" rgba=".3 .6 .9 1"/>']:
        _, _, model, data = scene(geom + '<camera pos="0 0 3" resolution="17 9"/>', dtype)
        result = raster.run(model, data)
        compare_images(result, exhaustive(model, data), dtype)
        check(result.raster_depth, np.full(result.raster_depth.shape, 3 if geom else -1), dtype)


@pytest.mark.parametrize('dtype', DTYPES)
def test_two_environments_three_cameras_isolated(raster, dtype):
    _, _, model, data = scene('<geom type="box" size=".5 .6 .2"/>' + ''.join(
        f'<camera pos="{offset} 0 3" resolution="17 9"/>' for offset in [0, .5, 1]), dtype, 2)
    position = data.geom_xpos.copy()
    position[1, 0, 0] += .7
    data = data.replace(geom_xpos=position)
    result = raster.run(model, data)
    compare_images(result, exhaustive(model, data), dtype)
    camera = data.cam_xpos.copy()
    camera[0, 1, 0] += 1
    changed = raster.run(model, data.replace(cam_xpos=camera))
    for name in OUTPUTS:
        np.testing.assert_array_equal(getattr(result, name)[1], getattr(changed, name)[1])
        np.testing.assert_array_equal(getattr(result, name)[0, [0, 2]], getattr(changed, name)[0, [0, 2]])
    assert np.any(result.raster_geomid[0] != result.raster_geomid[1])
    check_ray_run(model, data, result)


def raw_bins(m, d):
    from neuron_sim.render.core.raster_setup.static import drawn_primitives, make_raster_tiles
    from neuron_sim.render.core.raster_setup import reference as _raster_setup
    coef, mask = _raster_setup.coefficients(_raster_setup.transform(m, d))
    return _raster_setup.bin(coef, mask & drawn_primitives(m), make_raster_tiles(m))


def check_diagnostics(m, d, result, bins):
    from neuron_sim.render.core.raster.static import BINDING
    from neuron_sim.render.core.raster_setup import reference as _raster_setup
    expected = _raster_setup.record_overflow(d, bins)
    np.testing.assert_array_equal(result.flags, expected.flags)
    np.testing.assert_array_equal(result.overflow_count, expected.overflow_count)
    changed = set(BINDING.writes)
    for name, value in d.__dict__.items():
        if isinstance(value, np.ndarray) and name not in changed:
            np.testing.assert_array_equal(getattr(result, name), value)


@pytest.mark.parametrize('dtype', DTYPES)
def test_humanoid_tessellation_leaves_the_unique_plane_in_its_bucket(raster, dtype):
    """The humanoid's capsules and spheres put far more than BIN_CAPACITY tessellation triangles over the tile
    of a pixel only the floor reaches; the pixel stage intersects curved geoms exactly, so binning skips those
    triangles: the floor keeps its slot and the tile does not overflow."""
    from neuron_sim.runtime.layout_render import BIN_CAPACITY
    from neuron_sim.render.core.raster.static import pixels
    from neuron_sim.render.core.raster_setup import reference as _raster_setup
    from neuron_sim.render.core.raster_setup.static import drawn_primitives, make_raster_tiles
    from neuron_sim.render.core.ray import reference as ray
    mjm = testing.model('humanoid')
    mjm.cam_resolution[:] = [32, 24]
    mjm, sources, model, data = loaded(mjm, dtype, 4)
    flags = data.flags.copy()
    flags[1] = 8
    counts = data.overflow_count.copy()
    counts[:, counter_index('raster_overflow')] = np.arange(4) + 7
    data = data.replace(flags=flags, overflow_count=counts)
    snapshots = {name: value.copy() for name, value in data.__dict__.items() if isinstance(value, np.ndarray)}
    bins = raw_bins(model, data)
    tiles, directions = pixels(model)
    tile, lane = np.argwhere(tiles.indices == 14 * 32 + 1)[0]
    coef, mask = _raster_setup.coefficients(_raster_setup.transform(model, data))
    values = coef[0, 0] @ directions[0, tile, lane]
    hits = np.flatnonzero(mask[0, 0] & np.all(values[:, :3] >= 0, axis=-1) & (values[:, 3] > 0))
    assert len(hits) == 1 and hits[0] in bins.indices[0, 0, tile]
    assert bins.overflow[0, 0, tile] == 0 and not bins.overflow.any()
    every = _raster_setup.bin(coef, mask, make_raster_tiles(model))
    assert every.overflow[0, 0, tile] > 0 and hits[0] not in every.indices[0, 0, tile]
    assert (mask[0, 0] & drawn_primitives(model)).sum() < BIN_CAPACITY < mask[0, 0].sum()
    result = raster.run(model, data)
    assert result.raster_geomid[0, 0, 14, 1] == 0
    pitch = 2 * np.tan(np.deg2rad(float(mjm.cam_fovy[0])) / 2) / 24
    local = np.array([(1.5 - 16) * pitch, (12 - 14.5) * pitch, -1])
    norm = np.linalg.norm(local)
    direction = sources[0].cam_xmat[0].reshape(3, 3) @ (local / norm)
    origin = sources[0].cam_xpos[0].copy()
    gid = np.array([-1], dtype=np.int32)
    distance = mujoco.mj_ray(mjm, sources[0], origin, direction, None, 1, -1, gid)
    assert gid[0] == 0
    check(result.raster_depth[0, 0, 14, 1], distance / norm, dtype)
    traced = ray.run(model, data.replace(ray_pnt=np.broadcast_to(origin, (4, 1, 3)).astype(dtype),
                                        ray_vec=np.broadcast_to(direction, (4, 1, 3)).astype(dtype)))
    assert traced.ray_geomid[0, 0] == result.raster_geomid[0, 0, 14, 1]
    check_diagnostics(model, data, result, bins)
    for name, value in snapshots.items():
        np.testing.assert_array_equal(getattr(data, name), value)


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('tied', [False, True])
def test_overflow_later_triangle_and_cross_batch_ties(raster, dtype, tied):
    from neuron_sim.runtime.layout_render import BIN_CAPACITY
    from neuron_sim.render.core.render_mesh import make_render_mesh
    from neuron_sim.render.core.raster_setup import reference as _raster_setup
    front = '<geom type="box" pos="2 0 1" size="2 10 .01"/>'
    if tied:
        front = '<geom type="box" size="10 10 .1"/>'
    world = front * 70 + '<geom type="box" size="10 10 .1"/>'
    _, _, model, data = scene(world + '<camera pos="0 0 3" fovy="90" resolution="16 8"/>', dtype, 2)
    position = data.geom_xpos.copy()
    position[1, :, 2] += 20
    flags, counts = data.flags.copy(), data.overflow_count.copy()
    flags[1] = 8
    counts[1] = 3
    data = data.replace(geom_xpos=position, flags=flags, overflow_count=counts)
    bins = raw_bins(model, data)
    assert np.any(bins.overflow > 0)
    assert not np.any(bins.overflow[1])
    assert (make_render_mesh(model).ntri % BIN_CAPACITY) != 0
    with patch.object(raster, '_winner', wraps=raster._winner) as batches:
        with patch.object(_raster_setup, 'record_overflow', wraps=_raster_setup.record_overflow) as record:
            result = raster.run(model, data)
        assert record.call_count == 1
    assert all(call.args[0].shape[-3] <= BIN_CAPACITY for call in batches.call_args_list)
    compare_images(result, exhaustive(model, data), dtype)
    assert result.raster_geomid[0, 0, 4, 1] == (0 if tied else 70)
    if not tied:
        mesh = make_render_mesh(model)
        assert not np.any(mesh.tri_geom[np.maximum(bins.indices[0, 0, 0], 0)] == 70)
    reversed_bins = bins._replace(indices=bins.indices[..., ::-1])
    with patch.object(_raster_setup, 'bin', return_value=reversed_bins):
        reordered = raster.run(model, data)
    for name in OUTPUTS:
        np.testing.assert_array_equal(getattr(result, name), getattr(reordered, name))
    check_ray_run(model, data, result)
    check_diagnostics(model, data, result, bins)
    np.testing.assert_array_equal(result.flags[1], data.flags[1])
    np.testing.assert_array_equal(result.overflow_count[1], data.overflow_count[1])


@pytest.mark.parametrize('dtype', DTYPES)
def test_binding_cache_no_cameras_and_precision(raster, dtype):
    from neuron_sim.render.core.raster.static import BINDING, pixels
    _, _, model, data = scene('', dtype, 2)
    assert raster.BINDING is BINDING
    assert pixels(model) is pixels(model)
    result = raster.run(model, data)
    for name in OUTPUTS:
        assert getattr(result, name).shape == getattr(data, name).shape
    assert result.raster_depth.dtype == dtype
    assert result.raster_rgb.dtype == dtype
    assert result.raster_normal.dtype == dtype


@pytest.mark.parametrize('option', ['transparent', 'orthographic'])
def test_unsupported_options(raster, option):
    world = '<geom type="box" size="1 1 1"/><camera pos="0 0 3" resolution="4 4"/>'
    if option == 'transparent':
        world = world.replace('size="1 1 1"', 'size="1 1 1" rgba="1 1 1 .5"')
    if option == 'orthographic':
        world = world.replace('<camera ', '<camera projection="orthographic" ')
    _, _, model, data = scene(world, np.float64)
    with pytest.raises(NotImplementedError):
        raster.run(model, data)


@pytest.mark.parametrize('dtype', DTYPES)
def test_rotated_world_normals_and_finite_plane(raster, dtype):
    _, _, model, data = scene('<geom type="plane" size=".8 1 .1" euler="15 20 5"/>'
                              '<geom type="box" pos=".4 .1 .5" size=".2 .3 .1" euler="30 20 10"/>'
                              '<camera pos="0 0 3" euler="0 8 4" resolution="19 11"/>'
                              '<light dir=".2 .4 -1"/>', dtype)
    result = raster.run(model, data)
    compare_images(result, exhaustive(model, data), dtype)
    hit = result.raster_geomid >= 0
    assert np.any(hit)
    check(np.linalg.norm(result.raster_normal[hit], axis=-1), np.ones(np.count_nonzero(hit)), dtype)


SPHERE = '<geom type="sphere" size="1" rgba=".2 .6 .9 1"/>'
CAMERA = '<camera pos="0 0 3" resolution="32 24" fovy="45"/>'


def c_pixel(mjm, source, row, col):
    width, height = mjm.cam_resolution[0]
    pitch = 2 * np.tan(np.deg2rad(mjm.cam_fovy[0]) / 2) / height
    local = np.array([(col + .5 - width / 2) * pitch, (height / 2 - row - .5) * pitch, -1])
    length = np.linalg.norm(local)
    unit = source.cam_xmat[0].reshape(3, 3) @ (local / length)
    gid, face = np.full(1, -1, dtype=np.int32), np.zeros(3)
    dist = mujoco.mj_ray(mjm, source, source.cam_xpos[0], unit, None, True, -1, gid, face)
    return gid[0], dist / length if dist >= 0 else -1, face


@pytest.mark.parametrize('dtype', DTYPES)
def test_unit_sphere_center_and_silhouette(raster, dtype):
    mjm, sources, model, data = scene(SPHERE + CAMERA, dtype)
    old = exhaustive(model, data, triangle_only=True)
    expected = exhaustive(model, data)
    gid, depth, face = c_pixel(mjm, sources[0], 12, 16)
    pixel = (0, 0, 12, 16)
    assert gid == 0 and old['raster_depth'][pixel] > depth + .005
    assert old['raster_geomid'][0, 0, 3, 10] == -1
    assert c_pixel(mjm, sources[0], 3, 10)[0] == 0 and c_pixel(mjm, sources[0], 3, 9)[0] == -1
    assert not raw_bins(model, data).overflow.any()
    result = raster.run(model, data)
    check(result.raster_depth[pixel], depth, dtype)
    check(result.raster_normal[pixel], face, dtype)
    check(result.raster_rgb[pixel], model.geom_rgba[gid, :3] * (.3 + .7 * face[2]), dtype)
    compare_images(result, expected, dtype)


@pytest.mark.parametrize('dtype', DTYPES)
def test_curve_occludes_plane_before_triangle_winner(raster, dtype):
    plane = '<geom type="plane" size="0 0 .01" pos="0 0 .995"/>'
    mjm, sources, model, data = scene(plane + SPHERE + CAMERA, dtype)
    pixel = (0, 0, 12, 16)
    gid, depth, _ = c_pixel(mjm, sources[0], 12, 16)
    assert gid == 1 and exhaustive(model, data, triangle_only=True)['raster_geomid'][pixel] == 0
    result = raster.run(model, data)
    assert result.raster_geomid[pixel] == gid
    check(result.raster_depth[pixel], depth, dtype)
    compare_images(result, exhaustive(model, data), dtype)


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('kind,size', [('ellipsoid', '.9 .5 .7'), ('capsule', '.4 .6'), ('cylinder', '.5 .6')])
def test_rotated_curved_image(raster, dtype, kind, size):
    world = f'<geom type="{kind}" size="{size}" euler="47 12 5"/>'
    mjm, sources, model, data = scene(world + CAMERA + '<light dir=".5 0 -1"/>', dtype)
    result = raster.run(model, data)
    compare_images(result, exhaustive(model, data), dtype)
    for row, col in [(12, 16), (9, 14), (0, 0)]:
        gid, depth, face = c_pixel(mjm, sources[0], row, col)
        assert (gid == 0) == (row != 0)
        assert result.raster_geomid[0, 0, row, col] == gid
        check(result.raster_depth[0, 0, row, col], depth, dtype)
        check(result.raster_normal[0, 0, row, col], face, dtype)


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('sphere_first', [False, True])
def test_overflow_curve_and_coplanar_tie(raster, dtype, sphere_first):
    plane = '<geom type="plane" size="0 0 .01" pos="0 0 1"/>'
    world = (SPHERE + plane if sphere_first else plane + SPHERE) + '<geom type="box" size="2 2 .1"/>' * 70
    mjm, sources, model, data = scene(world + CAMERA.replace('32 24', '17 9'), dtype)
    gid, depth, face = c_pixel(mjm, sources[0], 4, 8)
    assert gid == 0 and depth == 2 and raw_bins(model, data).overflow[0, 0, 0] > 0
    result = raster.run(model, data)
    assert result.raster_geomid[0, 0, 4, 8] == gid
    check(result.raster_depth[0, 0, 4, 8], depth, dtype)
    check(result.raster_normal[0, 0, 4, 8], face, dtype)


@pytest.mark.parametrize('dtype', DTYPES)
def test_later_curve_batch_absent_from_bucket(raster, dtype):
    """The 129th sphere is drawn by its own curve batch: no bucket holds curved geoms, and their tessellation
    triangles, which the pixel stage never draws, neither fill a bucket nor count as overflow."""
    from neuron_sim.runtime.layout_render import BIN_CAPACITY
    from neuron_sim.render.core.render_mesh import make_render_mesh
    from neuron_sim.render.core.raster_setup import reference as _raster_setup
    from neuron_sim.render.core.raster_setup.static import make_raster_tiles
    right = '<geom type="sphere" pos="2 0 1" size="1"/>'
    left = '<geom type="sphere" pos="-1 0 0" size="1"/>'
    camera = '<camera pos="0 0 3" fovy="90" resolution="16 8"/>'
    mjm, sources, model, data = scene(right * BIN_CAPACITY + left + camera, dtype)
    gid, depth, face = c_pixel(mjm, sources[0], 4, 6)
    bins = raw_bins(model, data)
    assert gid == BIN_CAPACITY and not bins.overflow.any() and (bins.indices == -1).all()
    coef, mask = _raster_setup.coefficients(_raster_setup.transform(model, data))
    every = _raster_setup.bin(coef, mask, make_raster_tiles(model))
    assert every.overflow.item() > 0
    assert gid not in make_render_mesh(model).tri_geom[every.indices[every.indices >= 0]]
    result = raster.run(model, data)
    assert result.raster_geomid[0, 0, 4, 6] == gid
    check(result.raster_depth[0, 0, 4, 6], depth, dtype)
    check(result.raster_normal[0, 0, 4, 6], face, dtype)
    check_diagnostics(model, data, result, bins)


MODULE = 'tests.render.core.test_raster'
WITNESSES = ((0, 3, 11, True), (0, 21, 15, False), (1, 3, 19, True), (1, 3, 20, True), (1, 22, 16, False))


def humanoid():
    mjm = testing.model('humanoid')
    mjm.cam_resolution[:] = [32, 24]
    return mjm


def freeze(path):
    mjm = humanoid()
    _, states, _, _ = loaded(mjm, np.float64, 4)
    from tests.support.mujoco_reference import mjref
    public = mjref.make_state(mjm, seed=0, index=1005)
    np.savez(path, state1005=public.qpos, env2=states[2].qpos)


@pytest.fixture(scope='module')
def packet(tmp_path_factory):
    path = tmp_path_factory.mktemp('humanoid') / 'poses.npz'
    command = f'import sys; from {MODULE} import freeze; freeze(sys.argv[1])'
    subprocess.run([sys.executable, '-c', command, str(path)], check=True)
    return path


def restore(path, dtype):
    mjm = humanoid()
    states = []
    with np.load(path, allow_pickle=False) as poses:
        for name in ('state1005', 'env2'):
            state = mujoco.MjData(mjm)
            state.qpos[:] = poses[name]
            mujoco.mj_forward(mjm, state)
            states.append(state)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, states, model, dtype)
    return SimpleNamespace(mjm=mjm, model=model, data=data, image=raster.run(model, data), dtype=dtype)


@pytest.fixture(scope='module', params=DTYPES, ids=lambda dtype: dtype.__name__)
def frames(request, packet):
    return restore(packet, request.param)


def pixel_ray(frame, pixel):
    env, cam, row, col = pixel
    width, height = map(int, frame.mjm.cam_resolution[cam])
    pitch = 2 * np.tan(np.deg2rad(frame.model.cam_fovy[cam]) / 2) / height
    local = np.array([(col + .5 - width / 2) * pitch, (height / 2 - row - .5) * pitch, -1], dtype=frame.model.dtype)
    world = np.einsum('ij,j->i', frame.data.cam_xmat[env, cam], local)
    return frame.data.cam_xpos[env, cam], world


def candidates(frame, env, origin, world):
    data, model = frame.data, frame.model
    depth = np.array([mujoco.mju_rayGeom(data.geom_xpos[env, gid], data.geom_xmat[env, gid].ravel(),
                                         model.geom_size[gid], origin, world, kind)
                      for gid, kind in enumerate(model.geom_type)])
    return depth >= 0, depth


def check_winner(hit, depth, actual_id, actual_depth, dtype, segment):
    nearest = hit & (depth == np.min(depth[hit]))
    legal = np.flatnonzero(nearest)
    assert actual_id in (legal if dtype == np.float32 and segment == 'ray' else legal[:1])
    field = 'ray_dist' if segment == 'ray' else 'raster_depth'
    testing.assert_fields({field: actual_depth}, {field: depth[actual_id]}, segment, dtype=dtype)


def replay_pixel(frames, env, row, col, rounded_zero):
    cam = frames.mjm.camera('egocentric').id
    head = frames.mjm.geom('head').id
    pixel = env, cam, row, col
    origin, world = pixel_ray(frames, pixel)
    hit, depth = candidates(frames, env, origin, world)
    assert hit[head] and depth[head] == depth[hit].min()
    if not rounded_zero:
        floor = frames.mjm.geom('floor').id
        assert hit[floor] and depth[floor] > depth[head]
    image = frames.image
    check_winner(hit, depth, image.raster_geomid[pixel], image.raster_depth[pixel], frames.dtype, 'raster')
    dist, gid = ray.ray(frames.model, frames.data, origin, world)
    check_winner(hit, depth, gid[env], dist[env], frames.dtype, 'ray')

    rotation = frames.data.geom_xmat[env, head]
    point = np.einsum('i,ij->j', origin - frames.data.geom_xpos[env, head], rotation)
    direction = np.einsum('i,ij->j', world, rotation)
    size = frames.model.geom_size[head]
    actual = compare('sphere', size, point, direction, frames.dtype)
    assert np.dot(point, direction) > 0 and actual >= 0
    if rounded_zero and frames.dtype == np.float32:
        # The camera sits on the head's surface. The primitive, the ray path and the raster agree exactly on the
        # depth, which check_winner and compare hold to MuJoCo's. Whether that float32 depth rounds to exactly
        # zero depends on the rounding of the transformed pose (5.1e-09 on macOS arm64, 0 on x86-64 Linux), so
        # the exact zero is checked on a controlled surface ray: test_origin_rounded_onto_a_sphere_surface.
        assert depth[head] > 0 and actual == dist[env] == image.raster_depth[pixel]
        outside = point.copy()
        outside[0] = np.nextafter(size[0], frames.dtype(np.inf))
        assert compare('sphere', size, outside, direction, frames.dtype) == -1
    return pixel, hit, depth


@pytest.mark.parametrize('env,row,col,rounded_zero', WITNESSES,
                         ids=('state1005', 'state1005-occlusion', 'first', 'second', 'floor-behind-head'))
def test_pixel_identity(frames, env, row, col, rounded_zero):
    replay_pixel(frames, env, row, col, rounded_zero)


@pytest.mark.parametrize('dtype', DTYPES)
def test_origin_rounded_onto_a_sphere_surface(dtype):
    """A camera 1e-12 inside a sphere's surface looks outward through it, as the humanoid's egocentric camera
    does through its head (test_pixel_identity, state1005). MuJoCo, in double precision, gives the tiny exit
    distance. In float32 the camera position and the radius round to the same number, so the primitive, the
    ray path and the raster must all give exactly zero for that pixel and the sphere; in float64 they give
    MuJoCo's distance. One float32 step further out the ray misses."""
    radius = .09
    mjm, states, model, data = scene(f'''<geom name="ball" type="sphere" size="{radius}"/>
        <geom name="wall" type="plane" pos="2 0 0" zaxis="-1 0 0" size="0 0 .1"/>
        <camera pos="{radius - 1e-12} 0 0" xyaxes="0 -1 0 0 0 1" fovy="40" resolution="3 3"/>''', dtype)
    frame = SimpleNamespace(mjm=mjm, model=model, data=data)
    pixel = (0, 0, 1, 1)
    origin, world = pixel_ray(frame, pixel)
    assert np.isclose(world[0], 1) and model.geom_size[0, 0] == dtype(radius)
    exact = mujoco.mju_rayGeom(np.zeros(3), np.eye(3).ravel(), np.array([radius, 0, 0]), states[0].cam_xpos[0],
                               -states[0].cam_xmat[0].reshape(3, 3)[:, 2], mujoco.mjtGeom.mjGEOM_SPHERE)
    assert 0 < exact < 1e-11
    hit, depth = candidates(frame, 0, origin, world)
    assert hit[0] and hit[1] and depth[0] < depth[1]
    image = raster.run(model, data)
    dist, gid = ray.ray(model, data, origin, world)
    point = origin - data.geom_xpos[0, 0]
    actual = compare('sphere', model.geom_size[0], point, world, dtype)
    assert gid[0] == image.raster_geomid[pixel] == 0
    if dtype == np.float32:
        assert np.all(point == (dtype(radius), 0, 0))
        assert actual == dist[0] == image.raster_depth[pixel] == depth[0] == 0
    else:
        np.testing.assert_allclose([actual, dist[0], image.raster_depth[pixel]], exact, rtol=1e-3)
    outside = point.copy()
    outside[0] = np.nextafter(model.geom_size[0, 0], dtype(np.inf))
    assert compare('sphere', model.geom_size[0], outside, world, dtype) == -1


@pytest.mark.parametrize('dtype', DTYPES)
def test_origin_one_step_inside_a_sphere(dtype):
    """One float32 step inside the surface (where the humanoid's head pose lands on macOS arm64): the three paths
    give one tiny depth, held to MuJoCo's by the raster tolerance."""
    inside = float(np.nextafter(np.float32(.09), np.float32(0)))
    mjm, _, model, data = scene(f'''<geom name="ball" type="sphere" size=".09"/>
        <geom name="wall" type="plane" pos="2 0 0" zaxis="-1 0 0" size="0 0 .1"/>
        <camera pos="{inside!r} 0 0" xyaxes="0 -1 0 0 0 1" fovy="40" resolution="3 3"/>''', dtype)
    frame = SimpleNamespace(mjm=mjm, model=model, data=data)
    pixel = (0, 0, 1, 1)
    origin, world = pixel_ray(frame, pixel)
    hit, depth = candidates(frame, 0, origin, world)
    assert hit[0] and 0 < depth[0] < 1e-7
    image = raster.run(model, data)
    dist, gid = ray.ray(model, data, origin, world)
    check_winner(hit, depth, image.raster_geomid[pixel], image.raster_depth[pixel], dtype, 'raster')
    check_winner(hit, depth, gid[0], dist[0], dtype, 'ray')
    actual = compare('sphere', model.geom_size[0], origin - data.geom_xpos[0, 0], world, dtype)
    assert actual == dist[0] == image.raster_depth[pixel]


@pytest.mark.parametrize('dtype', DTYPES)
def test_outward_controls(dtype):
    radius = dtype(.09)
    outside = np.nextafter(radius, dtype(np.inf))
    point = [(outside, 0, 0), (radius / 2, 0, 0), (-2 * radius, 0, 0)]
    actual = compare('sphere', (radius, 0, 0), point, (2, 0, 0), dtype)
    assert actual[0] == -1 and np.all(actual[1:] > 0)
    testing.assert_fields({'ray_dist': actual[1:]}, {'ray_dist': np.array([radius / 4, radius / 2])},
                          'ray', dtype=dtype)


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('sphere_first', [True, False])
def test_exact_tie(dtype, sphere_first):
    sphere = '<geom type="sphere" size="1" rgba="1 0 0 1"/>'
    plane = '<geom type="plane" size="0 0 .1" pos="0 0 1" rgba="0 1 0 1"/>'
    camera = '<camera pos="0 0 3" resolution="1 1"/>'
    mjm, states, model, data = scene((sphere + plane if sphere_first else plane + sphere) + camera, dtype)
    frame = SimpleNamespace(mjm=mjm, model=model, data=data)
    pixel = (0, 0, 0, 0)
    origin, world = pixel_ray(frame, pixel)
    hit, depth = candidates(frame, 0, origin, world)
    assert hit.all() and depth[0] == depth[1]
    dist, gid = ray.ray(model, data, origin, world)
    check_winner(hit, depth, gid[0], dist[0], dtype, 'ray')
    image = raster.run(model, data)
    first, _, face = c_pixel(mjm, states[0], 0, 0)
    assert image.raster_geomid[pixel] == first == 0
    check_winner(hit, depth, first, image.raster_depth[pixel], dtype, 'raster')
    check(image.raster_normal[pixel], face, dtype)
    check(image.raster_rgb[pixel], model.geom_rgba[first, :3], dtype)


CAMERAS = {'left': '-1 0 4', 'right': '1 0 5'}
ORDER = tuple(CAMERAS)
BOXES = '''
    <geom name="back" type="box" size="1.43 .91 .125" rgba=".2 .4 .8 1"/>
    <geom name="front" type="box" size=".59 .67 .125" pos="-1 0 1.5" rgba=".8 .3 .1 1"/>
'''


def camera_inputs(dtype, nenv, order=ORDER, *, moved=None, occlusion=False):
    """Return model and raster input; moved is an (environment, camera name) pair."""
    cameras = ''.join(f'<camera name="{name}" pos="{CAMERAS[name]}" resolution="17 11"/>'
                      for name in order)
    mjm, _, model, data = scene(BOXES + cameras, dtype, nenv)
    cam_xpos = data.cam_xpos.copy()
    cam_xpos[..., 2] += np.arange(nenv, dtype=dtype)[:, None] / 256
    if moved is not None and moved[1] in order:
        env, name = moved
        cam_xpos[env, mjm.camera(name).id, 0] *= -1
    geom_xpos = data.geom_xpos.copy()
    if occlusion:
        geom_xpos[:, mjm.geom('front').id, 0] = 1
    return model, data.replace(cam_xpos=cam_xpos, geom_xpos=geom_xpos)


def single_camera_references(dtype, nenv, **frame):
    """Independent single-camera runs keyed by physical name, with no camera axis."""
    references = {}
    for name in ORDER:
        model, data = camera_inputs(dtype, nenv, (name,), **frame)
        image = raster.run(model, data)
        compare_images(image, exhaustive(model, data), dtype)
        references[name] = {field: getattr(image, field)[:, 0].copy() for field in OUTPUTS}
    return references


def assert_frames(image, references, order, dtype):
    expected = {field: np.stack([references[name][field] for name in order], axis=1)
                for field in OUTPUTS}
    compare_images(image, expected, dtype)


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_camera_order_and_tail(dtype, nenv):
    references = single_camera_references(dtype, nenv)
    for name, geomid, depth in [('left', 1, 2.375), ('right', 0, 4.875)]:
        view = references[name]
        np.testing.assert_array_equal(view['raster_geomid'][:, 5, 8], geomid)
        check(view['raster_depth'][:, 5, 8], depth + np.arange(nenv) / 256, dtype)
        assert np.all(np.any(view['raster_geomid'] == -1, axis=(1, 2)))
    for order in (ORDER, ORDER[::-1]):
        model, data = camera_inputs(dtype, nenv, order)
        assert_frames(raster.run(model, data), references, order, dtype)


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('target', [(3, 'left'), (128, 'right')])
def test_move_one_camera(dtype, target):
    env, name = target
    nenv = 129 if env == 128 else 7
    order = ORDER[::-1]
    model, data = camera_inputs(dtype, nenv, order)
    original = single_camera_references(dtype, nenv)
    first = raster.run(model, data)
    assert_frames(first, original, order, dtype)
    _, changed = camera_inputs(dtype, nenv, order, moved=target)
    next_view = single_camera_references(dtype, nenv, moved=target)[name]
    assert next_view['raster_geomid'][env, 5, 8] != original[name]['raster_geomid'][env, 5, 8]
    for field in OUTPUTS:
        original[name][field][env] = next_view[field][env]
    second = raster.run(model, first.replace(cam_xpos=changed.cam_xpos))
    assert_frames(second, original, order, dtype)


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('nenv', [1, 7])
def test_reuse_after_occlusion(dtype, nenv):
    model, data = camera_inputs(dtype, nenv)
    _, moved = camera_inputs(dtype, nenv, occlusion=True)
    original = single_camera_references(dtype, nenv)
    changed = single_camera_references(dtype, nenv, occlusion=True)
    for name in ORDER:
        before = original[name]['raster_geomid']
        after = changed[name]['raster_geomid']
        assert np.all(before[:, 5, 8] != after[:, 5, 8])
        assert np.all(np.any((before >= 0) != (after >= 0), axis=(1, 2)))
    image = data
    for poses, references in [(data, original), (moved, changed), (data, original)]:
        image = raster.run(model, image.replace(geom_xpos=poses.geom_xpos))
        assert_frames(image, references, ORDER, dtype)


@pytest.mark.parametrize('fault', ['axes', 'copy', 'depth', 'geomid', 'stale'])
def test_reject_misowned_frame(fault):
    dtype, nenv = np.float32, 2
    model, data = camera_inputs(dtype, nenv)
    image = raster.run(model, data)
    references = single_camera_references(dtype, nenv)
    assert_frames(image, references, ORDER, dtype)
    fields = {field: getattr(image, field).copy() for field in OUTPUTS}
    if fault == 'axes':
        fields = {field: values.swapaxes(0, 1) for field, values in fields.items()}
    elif fault == 'copy':
        for values in fields.values():
            values[:, 1] = values[:, 0]
    elif fault in ('depth', 'geomid'):
        values = fields['raster_' + fault]
        values[1, 1, 5, 8] = values[1, 0, 5, 8]
    else:
        old = raster.run(*camera_inputs(dtype, nenv, occlusion=True))
        stale = (old.raster_geomid >= 0) & (image.raster_geomid == -1)
        assert np.any(stale)
        for field, values in fields.items():
            values[stale] = getattr(old, field)[stale]
    with pytest.raises(AssertionError):
        assert_frames(image.replace(**fields), references, ORDER, dtype)


def crossing_scene(order, dtype):
    assets = '''
      <mesh name="left" inertia="shell" vertex="-5.25 -2.4 -3  10 -6.4 -8  -1.25 4.25 -5  0 0 -9" face="0 1 2"/>
      <mesh name="right" inertia="shell" vertex="-10 -6.4 -8  5.25 -2.4 -3  1.25 4.25 -5  0 0 -9" face="0 1 2"/>'''
    camera = '<camera resolution="16 8" fovy="90"/>'
    geoms = ''.join(f'<geom name="{name}" type="mesh" mesh="{name}"/>' for name in order)
    xml = f'<mujoco><asset>{assets}</asset><worldbody>{camera}{geoms}</worldbody></mujoco>'
    return loaded(mujoco.MjModel.from_xml_string(xml), dtype, 1)


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('order', [('left', 'right'), ('right', 'left')], ids=['left-first', 'right-first'])
def test_triangle_occlusion(dtype, order):
    mjm, (source,), model, data = crossing_scene(order, dtype)
    frame = SimpleNamespace(mjm=mjm, model=model, data=data)
    image = raster.run(model, data)
    assert image.raster_depth.dtype == dtype

    source.geom_xpos[:] = data.geom_xpos[0]
    source.geom_xmat[:] = data.geom_xmat[0].reshape(-1, 9)
    depths = np.empty((8, 16, 2))
    for row, col in np.ndindex(depths.shape[:2]):
        origin, direction = pixel_ray(frame, (0, 0, row, col))
        for geom in range(2):
            depths[row, col, geom] = mujoco.mj_rayMesh(mjm, source, geom, origin, direction)

    left, right = (mjm.geom(name).id for name in ('left', 'right'))
    assert 0 < depths[5, 5, left] < depths[5, 5, right] - .5
    assert 0 < depths[5, 10, right] < depths[5, 10, left] - .5
    assert depths[5, 3, left] > 0 > depths[5, 3, right]
    assert depths[5, 12, right] > 0 > depths[5, 12, left]
    assert (depths[0, 0] < 0).all()

    candidates = np.where(depths >= 0, depths, np.inf)
    nearest = candidates.min(axis=-1)
    assert not np.any(np.isfinite(nearest) & (candidates[..., 0] == candidates[..., 1]))
    expected_geom = np.where(np.isfinite(nearest), candidates.argmin(axis=-1), -1)
    np.testing.assert_array_equal(image.raster_geomid[0, 0], expected_geom)
    check(image.raster_depth[0, 0], np.where(np.isfinite(nearest), nearest, -1), dtype)


OCCLUSION_CAMERA = '<camera pos="0 0 0" resolution="16 16" fovy="90"/>'
PLANE = '<geom name="flat" type="plane" size="0 0 .1" pos="0 0 -5"/>'
PIXEL = (0, 0, 7, 8)
RASTER_CYLINDER_OCCLUSION_CAMERA = RASTER_ELLIPSOID_OCCLUSION_CAMERA = OCCLUSION_CAMERA

CYLINDER = '<geom name="cylinder" type="cylinder" size=".75 1.2" pos="2.45 .35 -6"/>'


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('nenv', [1, 3])
@pytest.mark.parametrize(('surface', 'col'), [('cap', 11), ('side', 10)])
def test_cylinder_occlusion(dtype, nenv, surface, col):
    winners = []
    for distance in (3, 8):
        position = f'{distance * (col - 7.5) / 8} {distance / 16} {-distance}'
        plane = f'<geom name="flat" type="plane" size="0 0 .1" pos="{position}"/>'
        mjm, _, model, data = scene(RASTER_CYLINDER_OCCLUSION_CAMERA + CYLINDER + plane, dtype, nenv)
        frame = SimpleNamespace(mjm=mjm, model=model, data=data)
        cylinder, flat = mjm.geom('cylinder').id, mjm.geom('flat').id
        image = raster.run(model, data)
        assert image.raster_depth.dtype == dtype
        for env in range(nenv):
            pixel = env, 0, 7, col
            origin, direction = pixel_ray(frame, pixel)
            hit, depth = candidates(frame, env, origin, direction)
            assert hit.all() and abs(depth[cylinder] - depth[flat]) > 1
            point = origin + depth[cylinder] * direction.astype(np.float64)
            local = (point - data.geom_xpos[env, cylinder]) @ data.geom_xmat[env, cylinder]
            radial = np.linalg.norm(local[:2])
            radius, half_height = model.geom_size[cylinder, :2]
            if surface == 'cap':
                assert radial < radius / 2
                check(local[2], half_height, np.float64)
            else:
                assert abs(local[2]) < half_height / 2
                check(radial, radius, np.float64)

            nearest = np.argmin(depth)
            assert image.raster_geomid[pixel] == nearest
            check(image.raster_depth[pixel], depth[nearest], dtype)
        winners.append(image.raster_geomid[:, 0, 7, col])
    np.testing.assert_array_equal(winners, np.repeat([[flat], [cylinder]], nenv, axis=1))


CONTROL = (0, 0, 7, 7)


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('pixel', [PIXEL, CONTROL], ids=['competition', 'control'])
def test_rotating_ellipsoid(dtype, pixel):
    for angle in (0, 72):
        ellipsoid = (f'<geom name="oval" type="ellipsoid" pos=".52 .36 -5.8" '
                     f'size="1.37 .71 .43" axisangle="0 1 0 {angle}"/>')
        mjm, _, model, data = scene(RASTER_ELLIPSOID_OCCLUSION_CAMERA + PLANE + ellipsoid, dtype)
        frame = SimpleNamespace(mjm=mjm, model=model, data=data)
        hit, depth = candidates(frame, pixel[0], *pixel_ray(frame, pixel))
        flat, oval = mjm.geom('flat').id, mjm.geom('oval').id
        assert hit[flat]
        if pixel == PIXEL:
            assert hit[oval]
            gap = depth[oval] - depth[flat]
            assert (gap if angle == 0 else -gap) > .25
        else:
            assert not hit[oval] or depth[flat] < depth[oval]

        image = raster.run(model, data)
        nearest = depth[hit].min()
        winners = np.flatnonzero(hit & (depth == nearest))
        assert image.raster_geomid[pixel] in (winners if dtype == np.float32 else winners[:1])
        assert image.raster_depth.dtype == dtype
        check(image.raster_depth[pixel], nearest, dtype)


def kernel_compare(model, data, got, name):
    from tests.support import kernel_contract_checks as _testing

    want = reference.run(model, data)
    for field in ('raster_geomid', 'flags', 'overflow_count'):
        np.testing.assert_array_equal(getattr(got, field), getattr(want, field), err_msg=field)
    _testing.assert_kernel_fields('raster', name, {'raster_depth': got.raster_depth},
                                  {'raster_depth': want.raster_depth})
    table = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']
    extra = np.zeros(want.raster_depth.shape, np.float64)
    curved = np.zeros(want.raster_depth.shape, bool)
    for gid, kind in enumerate(model.geom_type):
        if kind in (GeomType.SPHERE, GeomType.ELLIPSOID, GeomType.CAPSULE, GeomType.CYLINDER):
            radius = model.geom_size[gid, :3].min() if kind == GeomType.ELLIPSOID else model.geom_size[gid, 0]
            hit = want.raster_geomid == gid
            curved |= hit
            extra[hit] = 16 * np.finfo(np.float32).eps * want.raster_depth[hit] / radius
    for field in ('raster_normal', 'raster_rgb'):
        rules = testing._entry(table, 'raster', name, field)
        target = getattr(want, field).astype(np.float64)
        diff = abs(getattr(got, field) - target)
        bound = rules['kernel'] * (abs(target) + rules['floor']) + extra[..., None]
        assert np.all(diff <= bound), (field, (diff / bound).max())


def render(model, data, group, compiled, folder):
    from neuron_sim.render.core.raster import kernel as raster
    from tests.render.core.test_raster_setup import execute

    kernel = raster.build(model, group)
    assert kernel is raster.build(model, group) and kernel.sbuf_peak <= 212984
    assert raster.BINDING is reference.BINDING
    if compiled:
        batch = iter(range(data.nenv * model.ncam))
        return kernel.render(data, lambda *args: execute(kernel, args, True, folder / str(next(batch))))
    return kernel.simulate(data)


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_sphere_at_camera_surface(compiled, tmp_path):
    source = testing.model('humanoid')
    source.cam_resolution[:] = 32, 24
    _, states, model, data = loaded(source, np.float32, 3)
    data = data.replace(flags=np.array([8, 0, 16], np.int32), overflow_count=data.overflow_count + 2**24 + 5)
    got = render(model, data, 4, compiled, tmp_path)
    for col in (19, 20):
        location = 2, 2, 3, col
        assert got.raster_geomid[location] == 3
    gid, depth, _ = c_pixel(source, states[0], 14, 1)
    assert got.raster_geomid[0, 0, 14, 1] == gid == 0
    np.testing.assert_allclose(got.raster_depth[0, 0, 14, 1], depth, rtol=2e-6)
    kernel_compare(model, data, got, 'humanoid')


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)])
def test_boundary(compiled, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    source, states, model, _ = scene('<camera pos="0 0 3" resolution="17 9"/>'
                                     '<geom type="plane" pos="1 0 0" size="1 1 .1"/>', np.float32, 2)
    for state, delta in zip(states, (1e-9, -1e-9), strict=True):
        state.cam_xpos[0, 0] = delta
    data = loader.put_data(source, states, model, np.float32)
    if compiled:
        got = render(model, data, 4, True, tmp_path)
    else:
        with _testing.simulator_only():
            got = render(model, data, 4, False, tmp_path)
    kernel_compare(model, data, got, '*')
    for env, expected in enumerate((0, -1)):
        gid, depth, _ = c_pixel(source, states[env], 4, 8)
        assert got.raster_geomid[env, 0, 4, 8] == gid == expected
        np.testing.assert_allclose(got.raster_depth[env, 0, 4, 8], depth)


@pytest.mark.simulator
@pytest.mark.parametrize('world,row,col,winner', [
    (SPHERE + CAMERA, 3, 10, 0),
    ('<geom type="plane" size="0 0 .01" pos="0 0 .995"/>' + SPHERE + CAMERA, 12, 16, 1),
    ('<geom type="sphere" pos="2 0 1" size="1"/>' * 128 + '<geom type="sphere" pos="-1 0 0" size="1"/>' +
     '<camera pos="0 0 3" fovy="90" resolution="16 8"/>', 4, 6, 128),
], ids=['sphere', 'occlusion', 'later_curve'])
def test_curve(world, row, col, winner, tmp_path):
    source, states, model, data = scene(world, np.float32)
    got = render(model, data, 1, False, tmp_path)
    gid, depth, _ = c_pixel(source, states[0], row, col)
    assert got.raster_geomid[0, 0, row, col] == gid == winner
    np.testing.assert_allclose(got.raster_depth[0, 0, row, col], depth, rtol=2e-6)
    kernel_compare(model, data, got, '*')


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,resolution,geoms', [(1, '17 9', ''), (1, '64 64', SPHERE), (7, '32 24', SPHERE),
                                                  (129, '17 9', '<geom type="plane" size="0 0 .1"/>' * 2)])
def test_padding(nenv, resolution, geoms, tmp_path):
    from neuron_sim.render.core.raster import kernel as raster

    source, _, model, data = scene(geoms + CAMERA.replace('32 24', resolution), np.float32, nenv)
    assert source.ncam == 1
    data = data.replace(flags=np.arange(nenv, dtype=np.int32), overflow_count=data.overflow_count + 2**24 + 5)
    if nenv == 129:
        eye = data.cam_xpos.copy()
        eye[1::2, 0, 2] = -1
        eye[-1, 0, 2] = 4
        data = data.replace(cam_xpos=eye)
        for packet in raster.build(model, 4).batches(data):
            last_flags = packet[-2].ravel()
        np.testing.assert_array_equal(last_flags, [128, 0, 0, 0])
    got = render(model, data, 4 if nenv > 1 else 1, False, tmp_path)
    kernel_compare(model, data, got, '*')


@pytest.mark.simulator
@pytest.mark.parametrize('sphere_first', [False, True])
def test_equal_depth(sphere_first, tmp_path):
    plane = '<geom type="plane" size="0 0 .01" pos="0 0 1"/>'
    world = (SPHERE + plane if sphere_first else plane + SPHERE) + CAMERA.replace('32 24', '17 9')
    source, states, model, data = scene(world, np.float32)
    result = render(model, data, 1, False, tmp_path)
    gid, depth, _ = c_pixel(source, states[0], 4, 8)
    assert result.raster_geomid[0, 0, 4, 8] == gid == 0
    assert result.raster_depth[0, 0, 4, 8] == depth == 2
    kernel_compare(model, data, result, '*')


@pytest.mark.simulator
@pytest.mark.parametrize('kind,size', [('ellipsoid', '.9 .5 .7'), ('cylinder', '.5 .6'), ('capsule', '.4 .6')])
def test_rotated(kind, size, tmp_path):
    world = f'<geom type="{kind}" size="{size}" euler="47 12 5"/>' + CAMERA + '<light dir=".5 0 -1"/>'
    _, _, model, data = scene(world, np.float32)
    kernel_compare(model, data, render(model, data, 1, False, tmp_path), '*')


def freeze_public(path):
    source = testing.model('humanoid')
    from tests.support.mujoco_reference import mjref
    np.save(path, np.stack([mjref.make_state(source, seed=0, index=idx).qpos for idx in (1005, 1049)]))


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_public_exit_frames(compiled, tmp_path):
    path = tmp_path / 'poses.npy'
    command = f'import sys; from {MODULE} import freeze_public; freeze_public(sys.argv[1])'
    subprocess.run([sys.executable, '-c', command, str(path)], check=True)
    source = testing.model('humanoid')
    source.cam_resolution[:] = 32, 24
    _, states, model, _ = loaded(source, np.float32, 2)
    for state, qpos in zip(states, np.load(path, allow_pickle=False), strict=True):
        state.qpos[:] = qpos
    data = loader.put_data(source, testing.staged(source, states, 'mj_forward'), model, np.float32)
    got = render(model, data, 2, compiled, tmp_path)
    for env, col in ((0, 23), (1, 6), (1, 8)):
        assert got.raster_geomid[env, 2, 11, col] == 3
    kernel_compare(model, data, got, 'humanoid')


def assert_kernel_frames(image, references, order):
    """Compare every pixel in declaration order against named single-camera frames."""
    from tests.support import kernel_contract_checks as _testing

    expected = {field: np.stack([references[name][field] for name in order], axis=1) for field in OUTPUTS}
    actual = {field: getattr(image, field) for field in OUTPUTS}
    _testing.assert_kernel_fields('raster', '*', actual, expected)
    assert_frames(image, references, order, np.float32)


def raster_camera_ownership_render(model, data, folder=None):
    from neuron_sim.render.core.raster import kernel as raster
    from neuron_sim.runtime import conv as _conv
    from tests.render.core.test_raster_setup import execute
    from tests.support import kernel_contract_checks as _testing

    if folder is None:
        with _testing.simulator_only():
            image, info = _conv.run_segment(model, data, 'raster')
        assert info['executed'] == 'simulator'
        return image

    kernel = raster.build(model, G=1)
    batches = (data.nenv + kernel.frames - 1) // kernel.frames
    launches = iter(range(batches * model.ncam))
    image = kernel.render(data, lambda *args: execute(kernel, args, True, folder / str(next(launches))))
    assert next(launches, None) is None
    return image


@pytest.mark.parametrize('order', [ORDER, ORDER[::-1]], ids=['forward', 'reverse'])
@pytest.mark.parametrize('nenv,compiled', [pytest.param(1, True, marks=pytest.mark.compiled),
                                           pytest.param(1, False, marks=pytest.mark.simulator),
                                           pytest.param(7, False, marks=pytest.mark.simulator),
                                           pytest.param(129, False, marks=pytest.mark.simulator)])
def test_camera_order(nenv, compiled, order, tmp_path):
    model, data = camera_inputs(np.float32, nenv, order)
    image = raster_camera_ownership_render(model, data, tmp_path if compiled else None)
    references = single_camera_references(np.float32, nenv)
    assert_kernel_frames(image, references, order)
    for index, name in enumerate(order):
        depth = 2.375 if name == 'left' else 4.875
        check(image.raster_depth[:, index, 5, 8], depth + np.arange(nenv) / 256, np.float32)
        assert np.all(np.any(image.raster_geomid[:, index] == -1, axis=(1, 2)))
    if nenv == 129:
        copied = {field: getattr(image, field).copy() for field in OUTPUTS}
        for values in copied.values():
            values[-1] = values[0]
        with pytest.raises(AssertionError):
            assert_kernel_frames(image.replace(**copied), references, order)


@pytest.mark.parametrize('nenv,compiled', [pytest.param(129, True, marks=pytest.mark.compiled),
                                           pytest.param(129, False, marks=pytest.mark.simulator),
                                           pytest.param(1, False, marks=pytest.mark.simulator)])
def test_move_last_right(nenv, compiled, tmp_path):
    order = ORDER[::-1]
    target = (nenv - 1, 'right')
    model, data = camera_inputs(np.float32, nenv, order, moved=target)
    image = raster_camera_ownership_render(model, data, tmp_path if compiled else None)
    references = single_camera_references(np.float32, nenv, moved=target)
    assert_kernel_frames(image, references, order)
    right = order.index('right')
    np.testing.assert_array_equal(image.raster_geomid[:-1, right, 5, 8], 0)
    assert image.raster_geomid[-1, right, 5, 8] == 1

    swapped = {field: getattr(image, field)[:, ::-1].copy() for field in OUTPUTS}
    with pytest.raises(AssertionError):
        assert_kernel_frames(image.replace(**swapped), references, order)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7])
def test_restore_after_occlusion(nenv):
    model, data = camera_inputs(np.float32, nenv)
    _, changed = camera_inputs(np.float32, nenv, occlusion=True)
    original = single_camera_references(np.float32, nenv)
    first = raster_camera_ownership_render(model, data)
    assert_kernel_frames(first, original, ORDER)
    second = raster_camera_ownership_render(model, first.replace(geom_xpos=changed.geom_xpos))
    assert_kernel_frames(second, single_camera_references(np.float32, nenv, occlusion=True), ORDER)
    restored = raster_camera_ownership_render(model, second.replace(geom_xpos=data.geom_xpos))
    assert_kernel_frames(restored, original, ORDER)

    cleared = (second.raster_geomid >= 0) & (restored.raster_geomid == -1)
    assert np.all(cleared.any(axis=(1, 2, 3)))
    pixel = tuple(np.argwhere(cleared)[0])
    stale = {field: getattr(restored, field).copy() for field in OUTPUTS}
    for field, values in stale.items():
        values[pixel] = getattr(second, field)[pixel]
    with pytest.raises(AssertionError):
        assert_kernel_frames(restored.replace(**stale), original, ORDER)
