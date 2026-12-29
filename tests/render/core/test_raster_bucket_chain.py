"""Join captured tile slots to independent pixel-centre intersections on two finite planes."""

import numpy as np
import pytest

from neuron_sim.render.core.raster_setup.static import drawn_primitives, make_raster_tiles
from neuron_sim.render.core.raster_setup import reference as numpy_ref
from tests.render.core.test_raster_setup import execute
from tests.render.core.test_raster import scene

WORLD = '''
    <camera pos="0 0 4" resolution="28 16" fovy="90"/>
    <camera pos="2.35 .13 4.3" resolution="28 16" fovy="72"/>
    <geom type="plane" pos=".17 .09 .5" size="1.81 1.21 .1" rgba=".2 .4 .8 1"/>
    <geom type="plane" size=".9375 .48 .1" rgba=".9 .3 .1 1"/>
'''
MOTION = {
    'left': (-1.43, .23, 2.),
    'seam': (.57, .09, 2.),
    'behind': (.57, .09, -.43),
    'partial': (3.12, -.17, 2.),
    'outside': (4.68, -.17, 2.),
    'return': (.73, -.11, 1.85),
    'edge': (1.0625, .03, 2.),
}
EPS = 16 * np.finfo(np.float32).eps


def inputs(poses):
    _, _, model, data = scene(WORLD, np.float32, len(poses))
    positions = data.geom_xpos.copy()
    positions[:, 1] = poses
    return model, data.replace(geom_xpos=positions)


def capture(model, data, compiled, folder):
    from neuron_sim.render.core.raster_setup import kernel as _raster_setup
    from tests.support import kernel_contract_checks as _testing

    kernel = _raster_setup.build(model)
    assert kernel.sbuf_peak <= 212984
    if not compiled:
        with _testing.simulator_only():
            return kernel.simulate(data)
    batches = [execute(kernel, args, True, folder / f'front{index}')
               for index, args in enumerate(kernel.batches(data))]
    return tuple(np.concatenate(fields)[:data.nenv * model.ncam].reshape(data.nenv, model.ncam, *fields[0].shape[2:])
                 for fields in zip(*batches, strict=True))


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def level(request):
    return request.param == 'trn2'


@pytest.fixture(scope='module')
def chain(level, tmp_path_factory):
    from neuron_sim.render.core.raster import kernel as raster
    from tests.support import kernel_contract_checks as _testing

    folder = tmp_path_factory.mktemp('raster')
    model, data = inputs(list(MOTION.values()))
    buckets = capture(model, data, level, folder)
    kernel = raster.build(model)
    assert kernel.sbuf_peak <= 212984
    if level:
        launches = iter(range(data.nenv * model.ncam))
        image = kernel.render(data, lambda *args: execute(kernel, args, True, folder / f'image{next(launches)}'))
    else:
        with _testing.simulator_only():
            image = kernel.simulate(data)
    np.testing.assert_array_equal(image.flags, data.flags)
    np.testing.assert_array_equal(image.overflow_count, data.overflow_count)
    return model, data, buckets, image


def intersections(model, data, env, cam, rows, cols):
    width, height = model.cam_resolution[cam]
    pitch = 2 * np.tan(np.deg2rad(float(model.cam_fovy[cam])) / 2) / height
    eye = data.cam_xpos[env, cam].astype(float)
    center = data.geom_xpos[env].astype(float)
    depth = eye[2] - center[:, 2]
    offset = np.stack((cols - width / 2, height / 2 - rows), axis=-1) * pitch
    point = eye[:2] + offset[..., None, :] * depth[:, None]
    unit = .5 + (point - center[:, :2]) / (2 * model.geom_size[:, :2].astype(float))
    horizontal, vertical = np.moveaxis(unit, -1, 0)
    lower = np.stack((1 - horizontal, horizontal - vertical, vertical), axis=-1)
    upper = np.stack((1 - vertical, horizontal, vertical - horizontal), axis=-1)
    edges = np.stack((lower, upper), axis=-2) / depth[:, None, None]
    return edges.reshape(*rows.shape, 4, 3), depth


def check_slots(actual, expected):
    ids, local, overflow, lengths = actual
    assert ids.dtype == lengths.dtype == overflow.dtype == np.int32 and local.dtype == np.float32
    assert local.shape == (*expected.shape, 12)
    np.testing.assert_array_equal(overflow, 0)
    np.testing.assert_array_equal(lengths, (expected >= 0).sum(axis=-1))
    np.testing.assert_array_equal(ids, expected, err_msg='bucket address/order')


def ordered(model, data):
    coef, valid = numpy_ref.coefficients(numpy_ref.transform(model, data))
    return numpy_ref.bin(coef, valid & drawn_primitives(model), make_raster_tiles(model)).indices


def check_tile(model, data, env, cam, tile, bucket):
    ids, local, overflow, length = bucket
    top, left = (tile // 2) * 8, (tile % 2) * 16
    width = min(16, 28 - left)
    corners, depth = intersections(model, data, env, cam, top + np.array([0, 0, 8, 8]),
                                   left + np.array([0, width, 0, width]))
    margin = corners.max(axis=0).min(axis=-1)
    assert np.all(abs(margin) >= EPS)
    live = ids[:length]
    np.testing.assert_array_equal(np.sort(live), np.flatnonzero(margin >= 0), err_msg='candidate coverage')
    assert overflow == 0 and np.all(ids[length:] == -1)
    inverse = np.repeat(1 / depth, 2)
    base = corners[0]
    slopes = np.stack(((corners[1] - base) / width, (corners[2] - base) / 8, base), axis=-1)
    expected = np.zeros((4, 4, 3))
    expected[:, :3] = slopes
    expected[:, 3, 2] = inverse
    coefficients = local[:length].reshape(-1, 4, 3)
    ratio = abs(coefficients - expected[live]) / (1 + abs(expected[live]))
    assert np.all(ratio <= EPS), ('local address', tile, ratio.max())
    rows, cols = np.indices((8, width)) + .5
    edges, _ = intersections(model, data, env, cam, top + rows, left + cols)
    values = np.stack((cols, rows, np.ones_like(rows)), axis=-1) @ coefficients.reshape(-1, 3).T
    values = values.reshape(8, width, len(live), 4)
    hits = np.zeros(edges.shape[:-1], bool)
    hits[..., live] = (values[..., :3] >= 0).all(axis=-1)
    signed = edges.min(axis=-1)
    stable = abs(signed) >= EPS
    np.testing.assert_array_equal(hits[stable], signed[stable] >= 0)
    assert np.all(abs(values[..., 3] - inverse[live]) <= EPS * (1 + inverse[live]))
    return signed, depth, hits, ratio.max(initial=0)


def check_image(image, env, cam, signed, depth, hits, model):
    from tests.support import kernel_contract_checks as _testing

    must = signed >= EPS
    may = signed > -EPS
    boundary = np.any(must != may, axis=-1)
    assert boundary.sum() <= .01 * boundary.size
    if env == list(MOTION).index('edge') and cam == 0:
        assert boundary.any()
    ids = image.raster_geomid[env, cam]
    distance = image.raster_depth[env, cam]
    assert ids.dtype == np.int32 and distance.dtype == np.float32
    assert np.all((ids >= -1) & (ids < 2))
    possible = may.reshape(*ids.shape, 2, 2).any(axis=-1)
    required = must.reshape(*ids.shape, 2, 2).any(axis=-1)
    nearest = np.where(required, depth, np.inf).min(axis=-1)
    legal = (ids == -1) & np.isinf(nearest)
    for geom in range(2):
        legal |= (ids == geom) & possible[..., geom] & (depth[geom] <= nearest)
    assert legal.all(), 'illegal occlusion winner'
    covered = hits.reshape(*ids.shape, 2, 2).any(axis=-1)
    winner = np.where(covered, depth, np.inf).argmin(axis=-1)
    winner = np.where(covered.any(axis=-1), winner, -1)
    np.testing.assert_array_equal(ids[~boundary], winner[~boundary])
    errors = []
    for geom in (-1, 0, 1):
        mask = (winner == geom) & ~boundary
        mask |= boundary & (ids == geom)
        size = mask.sum()
        target = depth[geom] if geom >= 0 else -1
        color = model.geom_rgba[geom, :3] if geom >= 0 else np.zeros(3, np.float32)
        want = dict(raster_depth=np.full(size, target, np.float32),
                    raster_normal=np.tile(np.array([0, 0, geom >= 0], np.float32), (size, 1)),
                    raster_rgb=np.broadcast_to(color, (size, 3)))
        got = {key: getattr(image, key)[env, cam][mask] for key in want}
        _testing.assert_kernel_fields('raster', '*', got, want)
        errors.append(abs(distance[mask] - target).max(initial=0))
    np.testing.assert_array_equal(distance[ids == -1], -1)


def replay(model, data, buckets, env, cam):
    signed = np.empty((16, 28, 4))
    hits = np.empty_like(signed, dtype=bool)
    maximum = 0
    for tile in range(4):
        region = np.s_[tile // 2 * 8:tile // 2 * 8 + 8, tile % 2 * 16:tile % 2 * 16 + 16]
        bucket = tuple(field[env, cam, tile] for field in buckets)
        signed[region], depth, hits[region], ratio = check_tile(model, data, env, cam, tile, bucket)
        maximum = max(maximum, ratio)
    return signed, depth, hits, maximum


@pytest.mark.parametrize('phase', MOTION)
@pytest.mark.parametrize('cam', [0, 1])
def test_bucket_to_pixel(chain, phase, cam):
    model, data, buckets, image = chain
    env = list(MOTION).index(phase)
    signed, depth, hits, maximum = replay(model, data, buckets, env, cam)
    check_image(image, env, cam, signed, depth, hits, model)


def test_motion_witnesses(chain):
    model, data, buckets, image = chain
    check_slots(buckets, ordered(model, data))
    frames = dict(zip(MOTION, image.raster_geomid[:, 0], strict=True))
    for phase in ('seam', 'return'):
        assert np.all(frames[phase][7:9, 15:17] == 1)
    assert np.all(frames['behind'][7:9, 15:17] == 0)
    assert np.any(frames['partial'][:, -1] == 1) and not np.any(frames['outside'] == 1)
    assert np.any(image.raster_geomid[list(MOTION).index('outside'), 1] == 1)
    for phase in ('seam', 'behind'):
        env = list(MOTION).index(phase)
        for rows, cols in (([8, 8], [15, 16]), ([7, 8], [13, 13])):
            edges, _ = intersections(model, data, env, 0, np.array(rows) + .5, np.array(cols) + .5)
            shared = (edges.min(axis=-1) >= EPS).all(axis=0)
            assert shared[2:].any() and (edges[..., :2, :].min(axis=-1) >= EPS).any(axis=-1).all()


@pytest.mark.parametrize('fault', ['drop', 'address', 'primitive', 'camera'])
def test_reject_corruption(chain, fault):
    model, data, buckets, _ = chain
    env = list(MOTION).index('seam')
    ids, local, overflow, lengths = (field[env, 0, 3].copy() for field in buckets)
    if fault == 'drop':
        slot = np.flatnonzero(ids == 2).item()
        ids[slot:-1], local[slot:-1] = ids[slot + 1:], local[slot + 1:]
        lengths -= 1
    elif fault == 'address':
        local[:lengths] = np.roll(local[:lengths], 1, axis=0)
    elif fault == 'primitive':
        ids[:lengths] += 1
    else:
        ids, local, overflow, lengths = (field[env, 1, 3] for field in buckets)
    with pytest.raises(AssertionError, match='candidate coverage|local address'):
        check_tile(model, data, env, 0, 3, (ids, local, overflow, lengths))


@pytest.mark.parametrize('fault', ['hidden', 'depth', 'illegal_edge'])
def test_reject_image_fault(chain, fault):
    model, data, buckets, image = chain
    env = list(MOTION).index('edge' if fault == 'illegal_edge' else 'seam')
    signed, depth, hits, _ = replay(model, data, buckets, env, 0)
    ids, distance = image.raster_geomid.copy(), image.raster_depth.copy()
    if fault == 'illegal_edge':
        boundary = np.any(abs(signed) < EPS, axis=-1)
        assert (signed[boundary, :2].max(axis=-1) >= EPS).all()
        ids[env, 0][boundary] = -1
    elif fault == 'hidden':
        ids[env, 0, 8, 16] = 0
    else:
        distance[env, 0, 8, 16] = depth[0]
    corrupted = image.replace(raster_geomid=ids, raster_depth=distance)
    with pytest.raises(AssertionError, match='raster_depth' if fault == 'depth' else 'illegal occlusion'):
        check_image(corrupted, env, 0, signed, depth, hits, model)


@pytest.mark.parametrize('count', [1, 129])
def test_frame_packing(level, count, tmp_path):
    poses = [list(MOTION.values())[index % len(MOTION)] for index in range(count)]
    model, data = inputs(poses)
    buckets = capture(model, data, level, tmp_path)
    check_slots(buckets, ordered(model, data))
    max(replay(model, data, buckets, env, cam)[-1]
        for env, cam in np.ndindex(count, model.ncam))
