"""Check both NKI simulation and physical replay of the lowered trn2 program.

Independent pinhole, hemisphere and neighborhood reference for screen occlusion.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.render.texture.screen_occlusion.reference import screen_occlusion as reference
from neuron_sim.render.texture.screen_occlusion.reference import screen_occlusion
from tests.support import compiled
from tests.support.chip_probe import resources


def scene(envs=1):
    depth = np.full((envs, 2, 7, 9), 3., np.float32)
    normals = np.zeros((*depth.shape, 3), np.float32)
    normals[..., 2] = 1
    rotation = np.broadcast_to(np.eye(3, dtype=np.float32), (envs, 2, 3, 3)).copy()
    return depth, normals, np.array([55., 67.], np.float32), rotation


def check(inputs, batches, **options):
    from neuron_sim.render.texture.screen_occlusion import kernel

    expected = reference(*inputs, **options)
    envs = len(inputs[0])
    assert len(batches) == (envs + 127) // 128
    actual = []
    for name, parts, target in zip(kernel.BINDING.writes, zip(*batches, strict=True), expected, strict=True):
        for part in parts:
            assert part.shape == (128, 1, target[0].size, 1)
            assert part.dtype == target.dtype
        values = np.concatenate(parts)[:envs].reshape(target.shape)
        actual.append(values)
        if name == 'valid_count':
            assert_array_equal(values, target)
        else:
            assert np.all((0 <= values) & (values <= 1))
            assert_array_equal(values[target == 0], 0.)
            ratio = abs(values - target) / ((1 + abs(target)) * (16 * np.finfo(np.float32).eps))
            assert ratio.max() <= 1
    return kernel.ScreenOcclusion(*actual)


def compile_program(program, batch, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](program.function, *batch, artifacts_dir=str(folder),
                                               simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == program.instructions['DMA']
    assert compiler['instruction_counts'](folder)['GATHER'] > 0
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    compiler_root = Path(find_spec('neuronxcc').origin).parent
    driver = compiler_root / 'starfish/bin/walrus_driver'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(*inputs):
        for name, value in zip(program.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        for output in outputs:
            output.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={compiler_root / "pwp/pwp_bin_trainium/act_info.json"}',
                        f'--dve-root-json={compiler_root / "dve/dve_bin_gen3/dve_info.json"}'], cwd=work, check=True)
        return tuple(np.load(output) for output in outputs)

    return first, replay


@pytest.fixture(params=[pytest.param('level1', marks=pytest.mark.simulator),
                        pytest.param('level2', marks=pytest.mark.compiled)], scope='module')
def run(request, tmp_path_factory):
    programs = {}

    def launch(inputs, **options):
        from neuron_sim.render.texture.screen_occlusion import kernel

        spec, data = kernel.bind(*inputs, **options)
        if spec not in programs:
            program = kernel.build(spec)
            programs[spec] = program, program.simulate_batch if request.param == 'level1' else None
        program, execute = programs[spec]
        batches = program.batches(data)
        results = []
        if execute is None:
            first, execute = compile_program(program, next(batches), tmp_path_factory.mktemp('ao'))
            programs[spec] = program, execute
            results.append(first)
        results.extend(execute(*batch) for batch in batches)
        return check(inputs, results, **options)

    return launch


def test_plane_and_frame_edges(run):
    result = run(scene())
    assert not result.raw.any() and not result.filtered.any()
    assert result.valid_count[0, 0, 3, 4] == 12
    assert 0 < result.valid_count[0, 0, 0, 0] < 12


@pytest.mark.simulator
@pytest.mark.parametrize('edge', ['depth', 'normal', 'smooth'])
def test_tile_seam(run, edge):
    from neuron_sim.render.texture.screen_occlusion import kernel

    inputs = scene()
    depth, normal = inputs[:2]
    assert 3 * depth.shape[-1] + 5 == kernel.TILE
    depth[..., 5:] = 2.55 if edge == 'depth' else 2.78
    if edge == 'normal':
        normal[..., 5:, :] = (0., .65, .76)
    result = run(inputs)
    assert result.raw[0, 0, 3, 4] > 0
    patch = result.raw[0, 0, 2:5, 4:7].astype(np.float64)
    weights = np.outer([1, 2, 1], [1, 2, 1])
    if edge != 'smooth':
        weights[:, 0] = 0
    mean = (patch * weights).sum() / weights.sum()
    assert abs(result.filtered[0, 0, 3, 5] - mean) <= 16 * np.finfo(np.float32).eps * (1 + abs(mean))


def test_invalid_and_no_taps(run):
    inputs = scene(7)
    depth, normals = inputs[:2]
    depth[:, 0, :, :4] = (-1., 0., np.nan, np.inf)
    normals[:, 0, :, 4, :] = 0
    normals[:, 0, :, 5, 1] = np.nan
    normals[:, 0, :, 6, 0] = -np.inf
    depth[:, 1] = .09
    result = run(inputs)
    for field in result:
        assert not field[:, 0, :, :7].any() and not field[:, 1].any()
    assert result.valid_count[:, 0, :, 7:].any()


def test_moving_blocker(run):
    inputs = scene()
    depth = inputs[0]
    depth[..., 1:6, 1:3] = 2.52
    before = run(inputs)
    depth.fill(3.)
    depth[..., 1:6, 6:8] = 2.52
    after = run(inputs)
    for left, right in zip(before[:2], after[:2], strict=True):
        assert left[0, 0, 3, 3] > right[0, 0, 3, 3]
        assert right[0, 0, 3, 5] > left[0, 0, 3, 5]


def test_single_pixel_repeated_taps(run):
    depth, normals, angles, rotation = scene(7)
    depth = depth[:, :1, :1, :1]
    depth[::2] = .09
    depth[1::2] = 30.
    result = run((depth, normals[:, :1, :1, :1], angles[:1], rotation[:, :1]))
    assert_array_equal(result.valid_count.ravel(), [0, 12, 0, 12, 0, 12, 0])
    assert not result.raw.any() and not result.filtered.any()


def test_bias_and_radius_cutoff(run):
    inputs = scene()
    inputs[0][..., 5:] = 2.55
    assert run(inputs).raw.any()
    assert not run(inputs, bias=.5).raw.any()
    inputs[0][..., 5:] = 1.8
    assert not run(inputs).raw.any()


def test_rebind_views_and_tail(run):
    inputs = scene(129)
    depth, normal, angles, rotation = inputs
    rng = np.random.default_rng(147)
    depth[:] = rng.uniform(1.4, 2.2, depth.shape)
    normal[:] = rng.normal(size=normal.shape)
    rotation[:] = np.linalg.qr(rng.normal(size=rotation.shape))[0]
    before = run(inputs)
    assert before.raw[-1, 1].any()
    rotation[-1, 1] = np.eye(3)
    rotated = run(inputs)
    for original, changed in zip(before, rotated, strict=True):
        assert_array_equal(original[:-1], changed[:-1])
        assert_array_equal(original[-1, 0], changed[-1, 0])
        assert np.any(original[-1, 1] != changed[-1, 1])
    angles[1] = 43.
    zoomed = run(inputs)
    for original, changed in zip(rotated, zoomed, strict=True):
        assert_array_equal(original[:, 0], changed[:, 0])
        assert np.any(original[:, 1] != changed[:, 1])


def test_concave_corner(run):
    inputs = scene(7)
    depth, normals, angles, _ = inputs
    for camera, angle in enumerate(angles):
        rays = (np.arange(9) - 4) * (2 * np.tan(np.deg2rad(angle) / 2) / 7)
        wall = rays > .67 / 3
        depth[:, camera, :, wall] = (.67 / rays[wall])[:, None, None]
        normals[:, camera, :, wall, :] = (-1., 0., 0.)
    result = run(inputs, radius=1.27, bias=.023)
    assert result.raw[0, 0, 3, 5] > 0 and result.raw[0, 0, 3, 6] > 0


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _scene(dtype, height=11, width=17, nenv=1, angles=(55.,)):
    depth = np.full((nenv, len(angles), height, width), 3., dtype)
    normal = np.zeros((*depth.shape, 3), dtype)
    normal[..., 2] = 1
    rotation = np.broadcast_to(np.eye(3, dtype=dtype), (*depth.shape[:2], 3, 3)).copy()
    return depth, normal, np.array(angles, dtype), rotation


_OFFSETS = (
    (.30, 0, .25), (0, .30, .25), (-.30, 0, .25), (0, -.30, .25),
    (.43, .43, .32), (-.43, .43, .32), (-.43, -.43, .32), (.43, -.43, .32),
    (.88, 0, .12), (0, .88, .12), (-.88, 0, .12), (0, -.88, .12),
)


def _reference(depth, world, angle, rotation, radius, bias, lens=None):
    """Pixel by pixel in float64; ``lens`` a calibrated camera's (fx, fy, cx, cy), else square pixels from fovy."""
    height, width = depth.shape
    focal = height / (2 * math.tan(math.radians(angle) / 2))
    fx, fy, cx, cy = (focal, focal, width / 2, height / 2) if lens is None else lens
    raw = np.zeros_like(depth)
    filtered = np.zeros_like(depth)
    count = np.zeros(depth.shape, np.int32)
    normals = {}

    def point(row, col):
        axial = depth[row, col]
        return np.array([(col + .5 - cx) * axial / fx, (cy - row - .5) * axial / fy, -axial])

    for row, col in np.ndindex(depth.shape):
        if not 0 < depth[row, col] < math.inf or not np.isfinite(world[row, col]).all():
            continue
        normal = rotation.T @ world[row, col]
        if math.hypot(*normal) < 1e-15:
            continue
        normal /= math.hypot(*normal)
        normals[row, col] = normal
        nx, ny, nz = normal
        first = np.array([-ny, nx, 0] if abs(nz) < .9 else [nz, 0, -nx])
        first /= math.hypot(*first)
        frame = np.column_stack((first, np.cross(normal, first), normal))
        origin = point(row, col)
        contributions = []
        for offset in _OFFSETS:
            right, up, backward = origin + frame @ offset * radius
            if backward >= 0:
                continue
            dest_col = math.floor(cx - fx * right / backward)
            dest_row = math.floor(cy + fy * up / backward)
            if not (0 <= dest_row < height and 0 <= dest_col < width):
                continue
            surface = depth[dest_row, dest_col]
            if not 0 < surface < math.inf:
                continue
            count[row, col] += 1
            hit = point(dest_row, dest_col)
            if -backward - surface > bias and normal @ (hit - origin) > bias:
                contributions.append(max(radius - math.dist(origin, hit), 0) / radius)
        raw[row, col] = math.fsum(contributions) / max(1, count[row, col])

    for (row, col), normal in normals.items():
        if not count[row, col]:
            continue
        samples = []
        for other in range(max(0, row-1), min(height, row+2)):
            for side in range(max(0, col-1), min(width, col+2)):
                if not count[other, side] or normals[other, side] @ normal < .8:
                    continue
                if abs(depth[row, col] - depth[other, side]) <= radius / 4:
                    samples.extend([raw[other, side]] * 2**(int(other == row) + int(side == col)))
        filtered[row, col] = math.fsum(samples) / len(samples)
    return raw, filtered, count


def _check(scene, radius=1., bias=.01, lens=None):
    dtype = scene[0].dtype
    depth, world, fovy, rotation = (array.astype(np.float64) for array in scene)
    result = screen_occlusion(*scene, radius=radius, bias=bias, lens=lens)
    assert result.raw.dtype == result.filtered.dtype == dtype
    assert result.valid_count.dtype == np.int32
    for array, original in zip(scene, (depth, world, fovy, rotation), strict=True):
        np.testing.assert_array_equal(array, original)
    worst = np.zeros(2)
    for env, camera in np.ndindex(depth.shape[:2]):
        view = (env, camera)
        expected = _reference(depth[view], world[view], fovy[camera], rotation[view],
                              float(dtype.type(radius)), float(dtype.type(bias)), None if lens is None else lens[camera])
        np.testing.assert_array_equal(result.valid_count[view], expected[2])
        for index, actual in enumerate(result[:2]):
            reference = expected[index]
            values = actual[view]
            assert np.all((0 <= values) & (values <= 1))
            assert not values[reference == 0].any()
            ratio = abs(values - reference) / ((1 + abs(reference)) * (16 * np.finfo(dtype).eps))
            worst[index] = max(worst[index], ratio.max())
            assert ratio.max() <= 1, (view, index, ratio.max())
    return result


def test_plane_and_screen_edges(dtype):
    result = _check(_scene(dtype))
    assert not result.raw.any() and not result.filtered.any()
    assert result.valid_count[0, 0, 5, 8] == 12
    assert 0 < result.valid_count[0, 0, 0, 0] < 12


def test_reference_concave_corner(dtype):
    scene = _scene(dtype, 19, 27)
    depth, normal, fovy, _ = scene
    rays = (np.arange(27) - 13) * (2 * math.tan(math.radians(fovy[0]) / 2) / 19)
    wall = rays > .67 / 3
    depth[..., wall] = .67 / rays[wall]
    normal[..., wall, :] = (-1, 0, 0)
    result = _check(scene, radius=1.27)
    seam = np.flatnonzero(wall)[0] - 1
    for image in result[:2]:
        assert image[0, 0, 9, seam] > image[0, 0, 9, 6] == 0
        assert image[0, 0, 9, seam+1] > 0


def test_reference_moving_blocker(dtype):
    scene = _scene(dtype)
    depth = scene[0]
    depth[..., 3:8, 4:6] = 2.52
    before = _check(scene)
    depth.fill(3)
    depth[..., 3:8, 11:13] = 2.52
    after = _check(scene)
    for left, right in zip(before[:2], after[:2], strict=True):
        assert left[0, 0, 5, 6] > right[0, 0, 5, 6] == 0
        assert right[0, 0, 5, 10] > left[0, 0, 5, 10] == 0


@pytest.mark.parametrize('edge', ['normal', 'depth'])
def test_edge_filter(dtype, edge):
    scene = _scene(dtype)
    depth, normal = scene[:2]
    depth[..., 9:] = 2.55
    if edge == 'normal':
        normal[..., 9:, :] = (0, .65, .76)
        depth[..., 9:] = 2.78
    result = _check(scene)
    assert result.raw[0, 0, 5, 8] > 0
    patch = result.raw[0, 0, 4:7, 8:11].astype(np.float64)
    kernel = np.outer([1, 2, 1], [1, 2, 1])
    same_side = (patch[:, 1:] * kernel[:, 1:]).sum() / 12
    across_edge = (patch * kernel).sum() / 16
    actual = result.filtered[0, 0, 5, 9]
    assert abs(actual - same_side) <= 16 * np.finfo(dtype).eps * (1 + abs(same_side))
    assert abs(actual - same_side) < abs(actual - across_edge)
    assert np.any(result.raw != result.filtered)


def test_invalid_pixels_and_background(dtype):
    scene = _scene(dtype)
    depth, normal = scene[:2]
    depth[..., 4:8] = (-1, 0, np.inf, np.nan)
    normal[..., 8:10, :] = 0
    normal[..., 10, 0] = np.nan
    depth[..., 11:] = 2.5
    result = _check(scene)
    for output in result:
        assert not output[..., 4:11].any()


def test_behind_camera_and_no_taps(dtype):
    scene = _scene(dtype, 1, 1)
    scene[0].fill(.09)
    assert _check(scene).valid_count.item() == 0
    scene[0].fill(30)
    assert _check(scene).valid_count.item() == 12


def test_bias_and_distance_cutoff(dtype):
    scene = _scene(dtype)
    scene[0][..., 9:] = 2.55
    assert _check(scene).raw.any()
    assert not _check(scene, bias=.5).raw.any()
    scene[0][..., 9:] = 1.8
    assert not _check(scene).raw.any()


@pytest.mark.parametrize('nenv', [7, 129])
def test_independent_views(dtype, nenv):
    scene = _scene(dtype, 4, 5, nenv, (41., 68.))
    depth, normal, _, rotation = scene
    rng = np.random.default_rng(47)
    depth[:] = rng.uniform(1.4, 2.2, depth.shape)
    normal[:] = rng.normal(size=normal.shape)
    rotation[:] = np.linalg.qr(rng.normal(size=rotation.shape))[0]
    result = _check(scene, radius=1.13, bias=.023)
    assert result.raw[:, 0].any() and result.raw[:, 1].any()
    assert result.valid_count[-1, 1].any()
    depth[-1, 1] = -1
    updated = screen_occlusion(*scene, radius=1.13, bias=.023)
    for original, changed in zip(result, updated, strict=True):
        np.testing.assert_array_equal(original[:-1], changed[:-1])
        np.testing.assert_array_equal(original[-1, 0], changed[-1, 0])
        assert not changed[-1, 1].any()


# Calibrated cameras: two focal lengths and a principal point (``lens``, as layout_render.pinhole gives them)

LENS = (None, (6.5, 3.75, 2.25, 2.75))


@pytest.mark.parametrize('nenv', [3, 129])
def test_calibrated_views(dtype, nenv):
    """A fovy camera next to a calibrated one (fx 6.5, fy 3.75, axis at (2.25, 2.75) of a 5 x 4 image) against the
    pixel-by-pixel reference; the fovy camera's images are those of the call without ``lens``, bit for bit, and the
    calibrated camera's differ from what its fovy alone gives."""
    scene = _scene(dtype, 4, 5, nenv, (41., 68.))
    depth, normal, _, rotation = scene
    rng = np.random.default_rng(48)
    depth[:] = rng.uniform(1.4, 2.2, depth.shape)
    normal[:] = rng.normal(size=normal.shape)
    rotation[:] = np.linalg.qr(rng.normal(size=rotation.shape))[0]
    result = _check(scene, radius=1.13, bias=.023, lens=LENS)
    assert result.raw[:, 1].any() and result.valid_count[:, 1].any()
    plain = screen_occlusion(*scene, radius=1.13, bias=.023)
    for calibrated, square in zip(result, plain, strict=True):
        np.testing.assert_array_equal(calibrated[:, 0], square[:, 0])
        assert np.any(calibrated[:, 1] != square[:, 1])
    np.testing.assert_array_equal(screen_occlusion(*scene, radius=1.13, bias=.023, lens=(None, None)).raw, plain.raw)


def test_calibrated_plane(dtype):
    """A flat wall seen by an off-centre calibrated camera occludes nothing; read with the fovy pitch instead of
    the camera's (its rows and columns scaled apart), the same depths make a curved surface that occludes."""
    height, width = 11, 17
    lens = (9., 22., 6.5, 3.25)
    rows, cols = np.indices((height, width))
    right, up = (cols + .5 - lens[2]) / lens[0], (lens[3] - rows - .5) / lens[1]
    normal = np.array([.3, -.4, .866])
    normal /= np.linalg.norm(normal)
    depth = 3 / (normal[2] - normal[0] * right - normal[1] * up)      # n . (d right, d up, -d) = -3
    scene = (depth[None, None].astype(dtype), np.broadcast_to(normal, (1, 1, height, width, 3)).astype(dtype),
             np.array([50.], dtype), np.eye(3, dtype=dtype)[None, None])
    flat = _check(scene, radius=.8, bias=.01, lens=(lens,))
    assert flat.valid_count.any() and not flat.raw.any()
    assert screen_occlusion(*scene, radius=.8, bias=.01).raw.any()


@pytest.mark.parametrize('lens', [((1., 2., 3.),), ((0., 1., 2., 3.),), ((np.inf, 1., 2., 3.),),
                                  ((1., 1., np.nan, 3.),), (None, None), 'lens'])
def test_invalid_lens(lens):
    with pytest.raises(ValueError):
        screen_occlusion(*_scene(np.float32), lens=lens)


def test_kernel_calibrated_views(run):
    """The kernel with a calibrated camera (constants of its build) next to a fovy camera."""
    inputs = scene(129)
    depth, normal, _, rotation = inputs
    rng = np.random.default_rng(149)
    depth[:] = rng.uniform(1.4, 2.2, depth.shape)
    normal[:] = rng.normal(size=normal.shape)
    rotation[:] = np.linalg.qr(rng.normal(size=rotation.shape))[0]
    lens = (None, (8.5, 4.75, 3.25, 4.5))
    plain = run(inputs)
    calibrated = run(inputs, lens=lens)
    assert calibrated.raw[:, 1].any()
    for left, right in zip(plain, calibrated, strict=True):
        assert_array_equal(left[:, 0], right[:, 0])
        assert np.any(left[:, 1] != right[:, 1])
