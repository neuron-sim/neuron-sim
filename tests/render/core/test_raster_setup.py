"""Independent closed-form, MuJoCo C and pixel/triangle enumeration checks.

Then the kernel: identical camera-space inputs first, then whole frame batches and consumers.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.render.core.raster import reference as kernel_raster
from neuron_sim.render.core.raster.static import pixels
from neuron_sim.render.core.raster_setup import reference
from neuron_sim.render.core.raster_setup.static import drawn_primitives, make_raster_tiles
from neuron_sim.runtime import loader
from tests.render.core.test_raster import c_pixel
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing


@pytest.fixture
def raster():
    return reference


@pytest.fixture
def tables():
    from neuron_sim.render.core.raster_setup import static

    return static


def check(actual, expected, dtype):
    testing.assert_fields({'raster_depth': np.asarray(actual)},
                          {'raster_depth': np.asarray(expected, dtype=np.float64)}, 'raster', dtype=dtype)


def scene(world, dtype, nenv=1):
    mjm = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody>{world}</worldbody></mujoco>')
    sources = testing.staged(mjm, testing.states(mjm, nenv, seed=81), 'mj_forward')
    model = loader.put_model(mjm).cast(dtype)
    return mjm, sources, model, loader.put_data(mjm, sources, model, dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_front_face_and_homogeneous_weights(raster, dtype):
    vertices = np.array([[[[[-1, -1, -2], [1, -1, -2], [0, 1, -2]]]]], dtype=dtype)
    check(np.linalg.det(vertices.swapaxes(-1, -2)), [[[-8]]], dtype)
    coef, mask = raster.coefficients(vertices)
    assert coef.shape == (1, 1, 1, 4, 3) and coef.dtype == dtype
    np.testing.assert_array_equal(mask, [[[True]]])
    check(coef[..., :3, :] @ vertices.swapaxes(-1, -2), np.eye(3)[None, None, None], dtype)
    weights = coef[0, 0, 0] @ np.array([0, 0, -1], dtype=dtype)
    check(weights, [1 / 8, 1 / 8, 1 / 4, 1 / 2], dtype)
    direction = np.array([.1, .05, -1], dtype=dtype)
    check(np.asarray(1, dtype=dtype) / (coef[0, 0, 0, 3] @ direction), 2., dtype)
    unit = direction / np.linalg.norm(direction)
    check(np.asarray(1, dtype=dtype) / (coef[0, 0, 0, 3] @ unit), 2 * np.sqrt(1.0125), dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reverse_and_degenerate_are_invalid(raster, dtype):
    triangles = np.array([[[-1, -1, -2], [0, 1, -2], [1, -1, -2]],
                          [[0, 0, -2], [1, 0, -2], [2, 0, -2]],
                          [[0, 0, 0], [1, 0, 0], [0, 1, 0]]], dtype=dtype)[None, None]
    with np.errstate(all='raise'):
        coef, mask = raster.coefficients(triangles)
    assert not mask.any()
    np.testing.assert_array_equal(coef, np.zeros((1, 1, 3, 4, 3), dtype=dtype))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7])
def test_transform_batch_camera_isolation(raster, dtype, nenv):
    _, sources, model, data = scene(
        '<body pos=".3 -.4 1" euler="20 30 40"><freejoint/>'
        '<geom type="box" size=".4 .2 .3" pos=".1 .2 -.3" euler="10 20 30"/></body>'
        '<camera pos="0 0 4" euler="0 10 20" resolution="19 11"/>'
        '<camera pos="2 -1 3" euler="30 20 10" resolution="19 11"/>', dtype, nenv)
    from neuron_sim.render.core import render_mesh

    mesh = render_mesh.make_render_mesh(model)
    before = {name: getattr(data, name).copy() for name in ('geom_xpos', 'geom_xmat', 'cam_xpos', 'cam_xmat')}
    vertices = raster.transform(model, data)
    expected = np.empty((nenv, model.ncam, mesh.ntri, 3, 3))
    for env, source in enumerate(sources):
        for cam in range(model.ncam):
            for tri, geom in enumerate(mesh.tri_geom):
                world = mesh.tri_vert[tri].astype(np.float64) @ source.geom_xmat[geom].reshape(3, 3).T
                world += source.geom_xpos[geom]
                expected[env, cam, tri] = (world - source.cam_xpos[cam]) @ source.cam_xmat[cam].reshape(3, 3)
    check(vertices.tri_vert, expected, dtype)
    assert vertices.tri_vert.dtype == dtype
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(data, name), value)
    changed = data.cam_xpos.copy()
    changed[0, 1, 0] += 2
    altered = raster.transform(model, data.replace(cam_xpos=changed)).tri_vert
    np.testing.assert_array_equal(altered[:, 0], vertices.tri_vert[:, 0])
    np.testing.assert_array_equal(altered[1:], vertices.tri_vert[1:])
    assert np.any(altered[0, 1] != vertices.tri_vert[0, 1])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_real_box_front_depth_against_mj_ray(raster, dtype):
    mjm, sources, model, data = scene(
        '<geom type="box" size="1 1 1"/><camera pos="0 0 3" resolution="19 11"/>', dtype)
    transformed = raster.transform(model, data)
    coef, mask = raster.coefficients(transformed)
    direction = np.array([.1, .05, -1], dtype=dtype)
    values = coef[0, 0] @ direction
    hit = mask[0, 0] & np.all(values[:, :3] >= 0, axis=-1) & (values[:, 3] > 0)
    assert np.count_nonzero(hit) == 1
    depth = np.min(1 / values[hit, 3])
    geomid = np.array([-1], dtype=np.int32)
    unit = direction.astype(np.float64) / np.linalg.norm(direction.astype(np.float64))
    distance = mujoco.mj_ray(mjm, sources[0], np.array([0., 0., 3.]), unit, None, 1, -1, geomid)
    assert geomid[0] == 0
    check(depth, distance * -unit[2], dtype)
    check(depth, 2., dtype)
    assert depth != 4


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_cross_camera_plane_inside_outside_and_behind(raster, tables, dtype):
    vertices = np.array([[[[[-1, -1, -2], [1, -1, -2], [0, 1, 1]]]]], dtype=dtype)
    coef, mask = raster.coefficients(vertices)
    assert mask.item()
    check(coef[0, 0, 0] @ np.array([0, 0, -1], dtype=dtype), [.5, .5, 1, 2], dtype)
    outside = coef[0, 0, 0] @ np.array([3, 0, -1], dtype=dtype)
    assert np.any(outside[:3] < 0)
    behind = coef[0, 0, 0] @ np.array([0, -2, -1], dtype=dtype)
    assert behind[3] < 0
    corners = np.array([[[[-.1, -.1, -1], [.1, -.1, -1], [.1, .1, -1], [-.1, .1, -1]]]], dtype=dtype)
    result = raster.bin(coef, mask, tables.RasterTiles(corners, corners.mean(axis=-2)))
    assert result.indices[0, 0, 0, 0] == 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_infinite_planes_and_camera_side(raster, tables, dtype):
    _, _, model, data = scene(
        '<geom type="plane" size="0 0 .1" pos="0 0 1"/>'
        '<camera pos="0 0 3" resolution="19 11"/>'
        '<camera pos="0 0 0" resolution="19 11"/>', dtype, 7)
    vertices = raster.transform(model, data)
    assert vertices.tri_vert.shape == (7, 2, 0, 3, 3)
    coef, mask = raster.coefficients(vertices)
    np.testing.assert_array_equal(mask, np.broadcast_to([[[True], [False]]], (7, 2, 1)))
    check(coef[:, 0, 0] @ np.array([.3, -.2, -1], dtype=dtype), np.tile([1, 1, 1, .5], (7, 1)), dtype)
    result = raster.bin(coef, mask, tables.make_raster_tiles(model))
    np.testing.assert_array_equal(result.indices[:, 0, :, 0], 0)
    np.testing.assert_array_equal(result.indices[:, 1], -1)
    on_plane = data.cam_xpos.copy()
    on_plane[:, :, 2] = 1
    with np.errstate(all='raise'):
        _, mask = raster.coefficients(raster.transform(model, data.replace(cam_xpos=on_plane)))
    assert not mask.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_tilted_plane_appended_after_triangles_against_mj_ray(raster, dtype):
    mjm, sources, model, data = scene(
        '<geom type="box" size=".1 .1 .1" pos="4 0 0"/>'
        '<geom type="plane" size="0 0 .1" pos="0 0 .5" euler="15 25 0"/>'
        '<camera pos="0 0 3" euler="0 10 0" resolution="19 11"/>', dtype, 7)
    coef, mask = raster.coefficients(raster.transform(model, data))
    assert coef.shape == (7, 1, 13, 4, 3) and np.all(mask[..., -1])
    for env, source in enumerate(sources):
        direction = np.array([.2, -.1, -1], dtype=dtype)
        value = coef[env, 0, -1] @ direction
        check(value[:3], [1, 1, 1], dtype)
        ray = source.cam_xmat[0].reshape(3, 3) @ direction.astype(np.float64)
        ray /= np.linalg.norm(ray)
        geomid = np.array([-1], dtype=np.int32)
        distance = mujoco.mj_ray(mjm, source, source.cam_xpos[0], ray, None, 1, -1, geomid)
        assert geomid[0] == 1
        check(np.asarray(1, dtype=dtype) / value[3], distance / np.linalg.norm(direction.astype(np.float64)), dtype)


def test_transform_uses_data_precision(raster):
    mjm, sources, model, _ = scene('<geom type="box" size="1 1 1"/>'
                                  '<camera pos="0 0 3" resolution="19 11"/>', np.float64)
    data = loader.put_data(mjm, sources, model, np.float32)
    vertices = raster.transform(model, data)
    assert vertices.tri_vert.dtype == vertices.plane_normal.dtype == vertices.plane_offset.dtype == np.float32
    coef, _ = raster.coefficients(vertices)
    assert coef.dtype == np.float32


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_corner_culling_is_conservative(raster, tables, dtype):
    corners = np.array([[[[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1]]]], dtype=dtype)
    coef = np.zeros((1, 1, 5, 4, 3), dtype=dtype)
    coef[..., 2] = -1
    coef[0, 0, 0, 0] = [0, 0, 1]
    coef[0, 0, 1, 3] = [0, 0, 0]
    coef[0, 0, 2, :2] = [[1, 0, 0], [-1, 0, 0]]
    coef[0, 0, 3, 0] = [0, 0, 0]
    coef[0, 0, 4, 3] = [2, 0, 0]
    result = raster.bin(coef, np.ones((1, 1, 5), dtype=bool),
                        tables.RasterTiles(corners, corners.mean(axis=-2)))
    assert set(result.indices[result.indices >= 0]) == {2, 3, 4}
    assert not result.overflow.any() and not result.flags.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_overflow_nearest_count_flags_and_padding(raster, tables, dtype):
    from neuron_sim.runtime.flags import bit, counter_index
    from neuron_sim.runtime.layout_render import BIN_CAPACITY
    from neuron_sim.types import make_data_class

    count = BIN_CAPACITY + 9
    depths = np.random.default_rng(82).permutation(np.arange(1, count + 1)).astype(dtype)
    coef = np.zeros((3, 2, count, 4, 3), dtype=dtype)
    coef[..., :3, 2] = -1
    coef[..., 3, 2] = -1 / depths
    mask = np.ones((3, 2, count), dtype=bool)
    mask[1] = False
    mask[1, 1, :3] = True
    mask[2, 1, :9] = False
    corners = np.tile(np.array([[[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1]]], dtype=dtype), (2, 1, 1, 1))
    result = raster.bin(coef, mask, tables.RasterTiles(corners, corners.mean(axis=-2)))
    expected = np.argsort(depths)[:BIN_CAPACITY].astype(np.int32)
    np.testing.assert_array_equal(result.indices[0, :, 0], np.tile(expected, (2, 1)))
    np.testing.assert_array_equal(result.overflow, [[[9], [9]], [[0], [0]], [[9], [0]]])
    np.testing.assert_array_equal(result.flags, np.array([1, 0, 1], dtype=np.int32) << bit('RASTER_OVERFLOW'))
    assert result.indices.dtype == result.overflow.dtype == result.flags.dtype == np.int32
    np.testing.assert_array_equal(result.indices[1, 0], -1)
    assert set(result.indices[1, 1, 0, :3]) == {0, 1, 2}
    np.testing.assert_array_equal(result.indices[1, 1, 0, 3:], -1)
    exact_capacity = np.flatnonzero(mask[2, 1])
    exact_capacity = exact_capacity[np.argsort(depths[exact_capacity])]
    np.testing.assert_array_equal(result.indices[2, 1, 0], exact_capacity)
    column = counter_index('raster_overflow')
    cls = make_data_class(('flags', 'overflow_count'))
    data = cls(3, dtype, np.array([1, 2, 4], dtype=np.int32), np.full((3, column + 1), 7, dtype=np.int32))
    updated = raster.record_overflow(data, result)
    np.testing.assert_array_equal(updated.flags, data.flags | result.flags)
    np.testing.assert_array_equal(updated.overflow_count[:, column], [25, 7, 16])
    np.testing.assert_array_equal(data.overflow_count, 7)
    again = raster.record_overflow(updated, result)
    np.testing.assert_array_equal(again.overflow_count[:, column], [43, 7, 25])


def test_subnormal_determinant_and_non_finite_key(raster, tables):
    vertices = np.diag(np.array([1., 1., -1e-40], np.float32))[None, None, None]
    coef, mask = raster.coefficients(vertices)
    assert not mask.any()
    np.testing.assert_array_equal(coef, 0)
    count = 12
    coef = np.zeros((1, 1, count, 4, 3), dtype=np.float32)
    coef[..., :3, 2] = -1
    coef[..., 3, 2] = -1 / np.arange(1, count + 1, dtype=np.float32)
    coef[0, 0, 3, 3] = np.nan
    mask = np.ones((1, 1, count), dtype=bool)
    corners = np.array([[[[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1]]]], dtype=np.float32)
    result = raster.bin(coef, mask, tables.RasterTiles(corners, corners.mean(axis=-2)))
    ids = result.indices[0, 0, 0]
    np.testing.assert_array_equal(ids[:count - 1], [index for index in range(count) if index != 3])
    np.testing.assert_array_equal(ids[count - 1:], -1)
    np.testing.assert_array_equal(result.overflow, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_tile_directions_partial_edges_and_cache(tables, dtype):
    from neuron_sim.runtime.layout_render import pixel_dir, screen_tiles

    _, _, model, _ = scene('<camera fovy="45" resolution="19 11"/>'
                           '<camera fovy="80" resolution="19 11"/>', dtype)
    tiles = tables.make_raster_tiles(model)
    assert tiles is tables.make_raster_tiles(model)
    assert tiles.corners.shape == (2, 4, 4, 3)
    assert tiles.centers.shape == (2, 4, 3)
    assert tiles.corners.dtype == tiles.centers.dtype == dtype
    assert not tiles.corners.flags.writeable and not tiles.centers.flags.writeable
    layout = screen_tiles(11, 19)
    for cam in range(2):
        pitch = 2 * np.tan(np.deg2rad(float(model.cam_fovy[cam])) / 2) / 11
        check(tiles.centers[cam, :, 0], (layout.centers[:, 1] - 19 / 2) * pitch, dtype)
        check(tiles.centers[cam, :, 1], (11 / 2 - layout.centers[:, 0]) * pitch, dtype)
        directions = pixel_dir(model, cam).reshape(-1, 3)
        directions = directions / -directions[:, 2:3]
        for tile in range(4):
            pixels = directions[layout.indices[tile, layout.valid[tile]]]
            assert np.all(pixels[:, :2] >= tiles.corners[cam, tile, :, :2].min(axis=0))
            assert np.all(pixels[:, :2] <= tiles.corners[cam, tile, :, :2].max(axis=0))


def enumerate_hits(triangles, direction):
    """Moller-Trumbore in float64; enumerate every triangle, never setup coef."""
    first = triangles[:, 1] - triangles[:, 0]
    second = triangles[:, 2] - triangles[:, 0]
    cross = np.cross(direction, second)
    denominator = np.sum(first * cross, axis=-1)
    inv = np.divide(1., denominator, out=np.zeros_like(denominator), where=denominator != 0)
    relative = -triangles[:, 0]
    weight1 = np.sum(relative * cross, axis=-1) * inv
    other = np.cross(relative, first)
    weight2 = (other @ direction) * inv
    depth = np.sum(second * other, axis=-1) * inv
    return (denominator > 0) & (weight1 >= 0) & (weight2 >= 0) & (weight1 + weight2 <= 1) & (depth > 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('name,index', [('humanoid', 0), ('boxstack', 0), ('boxstack', 1)])
def test_all_pixels_all_triangles_no_missing_bins(raster, tables, dtype, name, index):
    from neuron_sim.runtime.layout_render import screen_tiles
    from neuron_sim.render.core.render_mesh import make_render_mesh

    mjm = testing.model(name, index)
    mjm.cam_resolution[:] = [19, 11]
    sources = testing.staged(mjm, testing.states(mjm, 3, seed=94), 'mj_forward')
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype)
    mesh = make_render_mesh(model)
    coef, mask = raster.coefficients(raster.transform(model, data))
    result = raster.bin(coef, mask, tables.make_raster_tiles(model))
    layout = screen_tiles(11, 19)
    exercised = np.zeros((3, model.ncam), dtype=np.int32)
    nonoverflow = np.zeros_like(exercised)
    for env, source in enumerate(sources):
        world = np.empty_like(mesh.tri_vert, dtype=np.float64)
        for tri, geom in enumerate(mesh.tri_geom):
            world[tri] = mesh.tri_vert[tri].astype(np.float64) @ source.geom_xmat[geom].reshape(3, 3).T
            world[tri] += source.geom_xpos[geom]
        for cam in range(model.ncam):
            triangles = (world - source.cam_xpos[cam]) @ source.cam_xmat[cam].reshape(3, 3)
            pitch = 2 * np.tan(np.deg2rad(mjm.cam_fovy[cam]) / 2) / 11
            for tile, tile_pixels in enumerate(layout.indices):
                if result.overflow[env, cam, tile]:
                    continue
                nonoverflow[env, cam] += 1
                present = set(result.indices[env, cam, tile])
                for pixel in tile_pixels[layout.valid[tile]]:
                    row, col = divmod(int(pixel), 19)
                    direction = np.array([(col + .5 - 19 / 2) * pitch, (11 / 2 - row - .5) * pitch, -1.])
                    hits = set(np.flatnonzero(enumerate_hits(triangles, direction)))
                    for plane, geom in enumerate(mesh.plane_geom):
                        normal = source.geom_xmat[geom].reshape(3, 3)[:, 2]
                        offset = normal @ (source.geom_xpos[geom] - source.cam_xpos[cam])
                        denominator = normal @ (source.cam_xmat[cam].reshape(3, 3) @ direction)
                        if offset < 0 and denominator < 0:
                            hits.add(mesh.ntri + plane)
                    assert hits <= present, (name, env, cam, tile, pixel, hits - present)
                    exercised[env, cam] += len(hits)
    assert np.all(nonoverflow > 0)
    assert np.all(exercised > 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_empty_geometry_and_cameras(raster, tables, dtype):
    for world in ('', '<camera resolution="19 11"/>'):
        _, _, model, data = scene(world, dtype, 7)
        coef, mask = raster.coefficients(raster.transform(model, data))
        assert coef.shape == (7, model.ncam, 0, 4, 3)
        assert coef.dtype == dtype
        result = raster.bin(coef, mask, tables.make_raster_tiles(model))
        assert result.indices.shape[:2] == (7, model.ncam)
        np.testing.assert_array_equal(result.indices, -1)
        assert not result.overflow.any() and not result.flags.any()


def packed(vertices):
    return np.broadcast_to(vertices.reshape(1, 1, -1, 9), (128, 1, len(vertices), 9)).copy()


def unpack(outputs):
    coefficients, valid = outputs
    return coefficients[:1].reshape(1, 1, -1, 4, 3), valid[:1, :, :, 0].astype(bool)


def execute(built, args, compiled, folder):
    if not compiled:
        import nki

        return nki.simulate(built.function)(*args)
    compiler = compiled_support.fresh()
    neff, outputs = compiler.compile_trn2(built.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    return outputs


@pytest.mark.simulator
@pytest.mark.parametrize('height', [-1., -.00001, -1e-40, 0., 1., -np.inf, np.nan])
def test_determinant(height):
    import nki

    from neuron_sim.render.core.raster_setup import kernel

    vertices = np.diag(np.array([1., 1., height], np.float32))[None]
    coef, valid = unpack(nki.simulate(kernel.build().function)(packed(vertices)))
    expected, mask = reference.coefficients(vertices[None, None])
    np.testing.assert_array_equal(valid, mask)
    testing.assert_fields({'raster_depth': coef}, {'raster_depth': expected}, 'raster', dtype=np.float32)


def pair(name, primitive_ids):
    source = testing.model(name)
    source.cam_resolution[:] = [32, 24]
    states = testing.staged(source, testing.states(source, 1, seed=94), 'mj_forward')
    model = loader.put_model(source).cast(np.float32)
    data = loader.put_data(source, states, model, np.float32)
    vertices = reference.transform(model, data).tri_vert[0, 0, primitive_ids]
    tiles = make_raster_tiles(model)
    return vertices, type(tiles)(tiles.corners[:1], tiles.centers[:1])


@pytest.mark.parametrize('name,primitive_ids,tile', [('boxstack', [8, 9], 1), ('humanoid', [4416, 4417], 0)])
@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)])
def test_pair_order(name, primitive_ids, tile, compiled, tmp_path):
    from neuron_sim.render.core.raster_setup import kernel

    vertices, tiles = pair(name, primitive_ids)
    corners, center = tiles.corners[0, tile], tiles.centers[0, tile]
    built = kernel.coefficient_probe(rows=2, tile=(corners, center))
    outputs = execute(built, (packed(vertices),), compiled, tmp_path)
    coef, valid = unpack(outputs[:2])
    expected, mask = reference.coefficients(vertices[None, None])
    np.testing.assert_array_equal(coef, expected)
    np.testing.assert_array_equal(valid, mask)
    want = reference.bin(expected, mask, tiles).indices[0, 0, tile]
    assert set(want[:2]) == {0, 1}
    key = reference._center_key(expected[..., 3, :], corners[None, 0], center[None])
    np.testing.assert_array_equal(outputs[2][0].ravel(), [1, 1])
    np.testing.assert_array_equal(outputs[3][0].ravel().view('I'), key.ravel().view('I'))
    np.testing.assert_array_equal(outputs[4][..., 0], np.broadcast_to(want, (128, 1, 128)))


def fixture(name, resolution, envs):
    source = testing.model(name) if isinstance(name, str) else name
    source.cam_resolution[:] = resolution
    states = testing.staged(source, testing.states(source, envs, seed=94), 'mj_forward')
    model = loader.put_model(source).cast(np.float32)
    return model, loader.put_data(source, states, model, np.float32)


def check_outputs(model, data, result):
    coef, valid = reference.coefficients(reference.transform(model, data))
    tiles = make_raster_tiles(model)
    want = reference.bin(coef, valid & drawn_primitives(model), tiles)
    ids, local, overflow, lengths = result
    np.testing.assert_array_equal(ids, want.indices)
    np.testing.assert_array_equal(overflow, want.overflow)
    np.testing.assert_array_equal(lengths, np.sum(want.indices >= 0, axis=-1))
    height = int(model.cam_resolution[0, 1])
    pitch = 2 * np.tan(np.deg2rad(model.cam_fovy) / 2) / height
    for env, cam, tile in np.ndindex(ids.shape[:3]):
        live = ids[env, cam, tile] >= 0
        rows = coef[env, cam, ids[env, cam, tile, live]]
        origin = tiles.corners[cam, tile, 0]
        expected = np.stack((rows[..., 0] * pitch[cam], rows[..., 1] * -pitch[cam],
                             rows[..., 0]*origin[0] + rows[..., 1]*origin[1] - rows[..., 2]), axis=-1)
        got = local[env, cam, tile, live].reshape(expected.shape)
        testing.assert_fields({'raster_depth': got}, {'raster_depth': expected}, 'raster', dtype=np.float32)


@pytest.mark.parametrize('name', ['boxstack', 'humanoid'])
@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)])
def test_complete(name, compiled, tmp_path):
    from neuron_sim.render.core.raster_setup import kernel

    model, data = fixture(name, (32, 24), 3)
    built = kernel.build(model)
    physical = execute(built, next(built.batches(data)), compiled, tmp_path)
    count = data.nenv * model.ncam
    result = tuple(field[:count, 0].reshape(data.nenv, model.ncam, *field.shape[2:]) for field in physical)
    check_outputs(model, data, result)


@pytest.mark.simulator
def test_segmented_tail():
    from neuron_sim.render.core.raster_setup import kernel

    model, data = fixture('boxstack', (64, 64), 1)
    built = kernel.build(model, max_segment=7)
    assert built.spans[-1][1] < built.segment_size
    assert [tile for start, size in built.spans for tile in range(start, start+size)] == list(range(32))
    check_outputs(model, data, built.simulate(data))


@pytest.mark.simulator
@pytest.mark.parametrize('max_batch', [7, 512])
def test_curved_tessellation_is_not_binned(max_batch):
    """Boxes between spheres, capsules, ellipsoids and cylinders: binning takes the boxes' triangles and the
    plane only, packed into batches across the curved geoms' runs (``max_batch`` 7 cuts inside a box), keeping
    primitive numbering, nearest-first order and the flat overflow (66 boxes face the camera with 132 triangles
    over the one tile, with the plane 5 more than a bucket holds)."""
    from neuron_sim.render.core.raster_setup import kernel
    from neuron_sim.render.core.render_mesh import make_render_mesh

    curved = ('<geom type="sphere" size=".3" pos="0 0 {z}"/>', '<geom type="capsule" size=".2 .3" pos="0 0 {z}"/>',
              '<geom type="ellipsoid" size=".3 .2 .1" pos="0 0 {z}"/>', '<geom type="cylinder" size=".2 .3" pos="0 0 {z}"/>')
    world = '<geom type="plane" size="0 0 .1" pos="0 0 -1"/>'
    for index in range(66):
        world += f'<geom type="box" size=".9 .9 .001" pos="0 0 {.02 * index:.2f}"/>'
        if index % 6 == 0:
            world += curved[index // 6 % 4].format(z=f'{.02 * index + .01:.2f}')
    source = mujoco.MjModel.from_xml_string(
        f'<mujoco><worldbody><camera pos="0 0 3"/>{world}</worldbody></mujoco>')
    model, data = fixture(source, (8, 8), 2)
    drawn = drawn_primitives(model)
    mesh = make_render_mesh(model)
    assert drawn.sum() == 66 * 12 + 1 and mesh.ntri > drawn.sum() + 11 * 64
    built = kernel.build(model, max_batch=max_batch)
    assert built.batch_size == min(max_batch, 66 * 12)
    result = built.simulate(data)
    check_outputs(model, data, result)
    ids, _, overflow, _ = result
    assert (overflow == 66 * 2 + 1 - 128).all() and drawn[ids[ids >= 0]].all()


@pytest.mark.simulator
@pytest.mark.parametrize('count', [128, 130])
def test_batch_cutline(count):
    from neuron_sim.render.core.raster_setup import kernel

    distances = [0.5]*127 + [1., *([np.nextafter(np.float32(1.), np.float32(0.))]*2 if count > 128 else [])]
    planes = ''.join(f'<geom type="plane" size="0 0 .1" pos="0 0 {-float(value)}"/>' for value in distances)
    source = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody><camera/>{planes}</worldbody></mujoco>')
    model, data = fixture(source, (8, 8), 1)
    built = kernel.build(model, max_batch=32)
    result = built.simulate(data)
    ids, _, overflow, _ = result
    check_outputs(model, data, result)
    assert ids.ravel()[-1] == min(128, count-1)
    assert overflow.item() == count-128


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)])
def test_group_and_padding(compiled, tmp_path):
    from neuron_sim.render.core.raster_setup import kernel

    model, data = fixture('boxstack', (16, 8), 129)
    built = kernel.build(model, G=4)
    args = next(built.batches(data))
    physical = execute(built, args, compiled, tmp_path)
    check_outputs(model, data, tuple(out.reshape(-1, *out.shape[2:])[:129, None] for out in physical))


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)])
def test_composed_consumer(compiled, tmp_path):
    import nki.language as nl

    from neuron_sim.render.core.raster_setup import kernel
    from neuron_sim.runtime import conv as _conv

    model, data = fixture('boxstack', (64, 64), 1)
    base = kernel.build(model)
    assert 1 < len(base.spans) <= 32
    cx = kernel.ResidentContext(1)
    fields = {name: cx.temp(*shape[2:]) for name, shape in zip((*kernel.BINDING.reads, 'coordinates'),
                                                                base.shapes, strict=True)}
    visits, head = cx.temp(32, 1), cx.temp(32, 1, nl.int32)
    cx.issue('fill', visits, visits, 0.)
    persistent = cx.begin_stream()

    def consume(context, segment):
        assert context is cx
        assert segment.mask == tuple(lane < segment.count for lane in range(7))
        for offset in range(segment.count):
            row = segment.start + offset
            counter = visits.rows(row, 1)
            context.issue('offset', counter, counter, 1.)
            context.issue('copy', head.rows(row, 1), segment.indices[offset].rows(0, 1))

    batch, size = kernel.emit(cx, model, fields, consume, max_segment=7)
    assert 0 < batch <= 512 and size == 7 and cx.peak <= _conv.CAPACITY
    probe = consumer_kernel(cx, base, persistent, (visits.slot, head.slot))
    actual_visits, actual_head = execute(probe, next(base.batches(data)), compiled, tmp_path)
    coef, valid = reference.coefficients(reference.transform(model, data))
    expected = reference.bin(coef, valid & drawn_primitives(model), make_raster_tiles(model))
    np.testing.assert_array_equal(actual_visits, 1.)
    np.testing.assert_array_equal(actual_head[0, 0, :, 0], expected.indices[0, 0, :, 0])


def consumer_kernel(cx, base, persistent, outputs):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.render.core.raster_setup import kernel
    from neuron_sim.runtime import conv as _conv

    shapes, dtypes, addr, ops = cx.shapes, cx.dtypes, cx.addresses, cx.ops

    @nki.jit
    def fused(pos, rot, eye, camera, coords):
        slots = kernel.resident_slots(shapes, dtypes, addr, persistent)
        for index, src in enumerate((pos, rot, eye, camera, coords)):
            nisa.dma_copy(dst=slots[index], src=src)
        with nl.no_reorder():
            kernel.execute_ops(slots, ops)
        result = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    return _conv.Kernel('consumer', (), (), 1, cx.instructions, cx.peak, fused, base.shapes)


def camera_probe(model, data, directions, compiled, folder, **limits):
    import nki.language as nl

    from neuron_sim.render.core.raster_setup import kernel
    from neuron_sim.runtime import conv as _conv

    base = kernel.build(model, **limits)
    cx = kernel.ResidentContext(1)
    fields = {name: cx.temp(*shape[2:]) for name, shape in zip((*kernel.BINDING.reads, 'coordinates'),
                                                                base.shapes, strict=True)}
    capacity = kernel.BIN_CAPACITY
    rows = len(directions) * capacity
    ids, values, hits = cx.temp(rows, 1, nl.int32), cx.temp(rows, 4), cx.temp(rows, 1, nl.int32)
    counts = cx.temp(len(directions), 2, nl.int32)
    persistent = cx.begin_stream()
    spans = []

    def consume(context, segment):
        assert context is cx
        spans.append((segment.start, segment.count))
        assert segment.mask == tuple(lane < segment.count for lane in range(base.segment_size))
        for offset, coef in enumerate(segment.coefficients):
            tile = segment.start + offset
            context.issue('copy', counts.rows(tile, 1).cols(0), segment.lengths[offset])
            context.issue('copy', counts.rows(tile, 1).cols(1), segment.overflow[offset])
            target = values.rows(tile * capacity, capacity)
            slot_ids = segment.indices[offset]
            context.issue('copy', ids.rows(tile * capacity, capacity), slot_ids)
            hit = context.binary('ge', slot_ids, 0.)
            for row in range(4):
                sample = kernel._sample(context, coef.cols(3 * row, 3), directions[tile][:2])
                context.issue('copy', target.cols(row), sample)
                if row == 3:
                    context.issue('neg', sample, sample)
                passes = context.binary('ge' if row < 3 else 'lt', sample, 0.)
                context.issue('mul', hit, hit, passes)
                context.release(passes)
                context.release(sample)
            context.issue('copy', hits.rows(tile * capacity, capacity), hit)
            context.release(hit)

    kernel.emit(cx, model, fields, lambda *_: None, consume_camera=consume, **limits)
    assert tuple(spans) == base.spans and cx.peak <= _conv.CAPACITY
    probe = consumer_kernel(cx, base, persistent, (ids.slot, values.slot, hits.slot, counts.slot))
    actual = execute(probe, next(base.batches(data)), compiled, folder)
    ids, values, hits = (out[:data.nenv, 0].reshape(data.nenv, len(directions), capacity, -1) for out in actual[:3])
    ids, hits = ids[..., 0], hits[..., 0]
    coef, mask = reference.coefficients(reference.transform(model, data))
    buckets = reference.bin(coef, mask & drawn_primitives(model), make_raster_tiles(model))
    np.testing.assert_array_equal(ids, buckets.indices[:, 0])
    np.testing.assert_array_equal(actual[3][:data.nenv, 0, :, 0], (ids >= 0).sum(axis=-1))
    np.testing.assert_array_equal(actual[3][:data.nenv, 0, :, 1], buckets.overflow[:, 0])
    for env, tile in np.ndindex(ids.shape[:2]):
        live = ids[env, tile] >= 0
        products = coef[env, 0, ids[env, tile, live]] * directions[tile]
        expected = products.sum(axis=-1)
        np.testing.assert_array_equal(values[env, tile, live], expected)
        np.testing.assert_array_equal(hits[env, tile, live], (expected[:, :3] >= 0).all(axis=1) & (expected[:, 3] > 0))
        assert not hits[env, tile, ~live].any()
    return ids, values, hits


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)])
def test_camera_plane_boundary(compiled, tmp_path):
    from neuron_sim.render.core.raster_setup import kernel

    source = mujoco.MjModel.from_xml_string('<mujoco><worldbody><camera pos="0 0 3" resolution="17 9"/>'
                                            '<geom type="plane" pos="1 0 0" size="1 1 .1"/></worldbody></mujoco>')
    states = []
    for delta in (1e-9, -1e-9):
        state = mujoco.MjData(source)
        mujoco.mj_forward(source, state)
        state.cam_xpos[0, 0] = delta
        states.append(state)
    model = loader.put_model(source).cast(np.float32)
    data = loader.put_data(source, states, model, np.float32)
    base = kernel.build(model)
    old = execute(base, next(base.batches(data)), compiled, tmp_path / 'old')
    for field in old:
        np.testing.assert_array_equal(field[0].view(np.uint32), field[1].view(np.uint32))
    assert not old[2].any()
    layout, rays = pixels(model)
    tile, lane = np.argwhere(layout.valid & (layout.indices == 4 * 17 + 8))[0]
    directions = rays[0, :, 0].copy()
    directions[tile] = rays[0, tile, lane]
    ids, values, hits = camera_probe(model, data, directions, compiled, tmp_path / 'camera')
    decision = hits[:, tile].any(axis=1)
    np.testing.assert_array_equal(decision, [True, False])
    np.testing.assert_array_equal(decision, [c_pixel(source, state, 4, 8)[0] == 0 for state in states])
    np.testing.assert_array_equal(decision, kernel_raster.run(model, data).raster_geomid[:, 0, 4, 8] == 0)


@pytest.mark.simulator
def test_camera_segmented_overflow(tmp_path):
    planes = ''.join(f'<geom type="plane" size="0 0 .1" pos="0 0 {-depth}"/>' for depth in range(130, 0, -1))
    source = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody><camera/>{planes}</worldbody></mujoco>')
    model, data = fixture(source, (33, 8), 1)
    ids, _, _ = camera_probe(model, data, pixels(model)[1][0, :, 0], False, tmp_path, max_segment=2, max_batch=32)
    np.testing.assert_array_equal(ids, np.broadcast_to(np.arange(129, 1, -1), (1, 3, 128)))


@pytest.mark.simulator
def test_reject_size_and_capacity():
    from neuron_sim.render.core.raster_setup import kernel
    from neuron_sim.runtime import conv as _conv

    model, _ = fixture('boxstack', (65, 8), 1)
    with pytest.raises(ValueError, match='1..64'):
        kernel.build(model)
    model, _ = fixture('boxstack', (32, 24), 1)
    with pytest.raises(_conv.CapacityError, match='bytes/partition'):
        kernel.build(model, G=32)


@pytest.mark.simulator
def test_partial_screen():
    from neuron_sim.render.core.raster_setup import kernel

    model, data = fixture('boxstack', (19, 11), 3)
    check_outputs(model, data, kernel.build(model).simulate(data))
