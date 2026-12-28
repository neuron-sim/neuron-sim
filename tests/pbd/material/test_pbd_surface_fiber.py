"""Closed-form tension, independent material sampling and shared-edge replay.

The kernel cases run the same dynamic fiber frames through NKI and compiled trn2 simulation.
"""

from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.material.pbd_surface_fiber.reference import _fiber_coefficients, _fiber_gradients, pbd_surface_fiber
from neuron_sim.pbd.material.pbd_surface_fiber.reference import SurfaceFiberStep
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources

NODES = np.array([[0, 1, 2], [3, 2, 1]], np.int32)
LIMIT = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, count=1, faces=1):
    triangles = np.array([[0, 1, 2], [3, 2, 1]], np.int32)[:faces]
    uv = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype)
    position = np.tile(np.array([[0, 0, 0], [2, 0, 0], [0, 0.75, 0], [1.5, 1.5, 0.5]], dtype), (count, 1, 1))
    shape = (count, faces)
    return dict(timestep=0.5, position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                inv_mass=np.ones(position.shape[:2], dtype), valid=np.ones(position.shape[:2], bool),
                triangles=triangles, material=np.tile(uv[triangles], (count, 1, 1, 1)),
                direction=np.tile(np.array([3, 0], dtype), (*shape, 1)), compliance=np.zeros(shape, dtype),
                constraint_valid=np.ones(shape, bool), iterations=1)


def _run(data):
    before = {name: field.tobytes() for name, field in data.items() if isinstance(field, np.ndarray)}
    with np.errstate(all='raise'):
        result = pbd_surface_fiber(**data)
    for name, content in before.items():
        assert data[name].tobytes() == content
    for index, field in enumerate(result):
        assert field.shape == data['position' if index < 3 else 'compliance'].shape
        assert field.dtype == data['position'].dtype and np.isfinite(field).all()
    assert (result.multiplier >= 0).all()
    stationary = ~data['valid'] | (data['inv_mass'] == 0)
    original = np.where(data['valid'][..., None], data['position'], 0)
    for field in (result.position, result.predicted_position):
        assert field[stationary].tobytes() == original[stationary].tobytes()
    assert result.velocity[stationary].tobytes() == np.zeros_like(original[stationary]).tobytes()
    return result


def reference_check(actual, expected):
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected))
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
    assert ratio <= 1


@pytest.mark.parametrize('axis', [[1, 0, 0], [0, 0, -1], [0, 0.6, 0.8]])
@pytest.mark.parametrize('weight,softness', [(0, 0), (1, 0), (0.5, 0.125)])
@pytest.mark.parametrize('iterations', [1, 5])
def test_axial_pull(dtype, axis, weight, softness, iterations):
    data = _case(dtype)
    data['position'][0, 1] = 2 * np.array(axis)
    data['position'][0, 2] = [-1, 1, 0]
    data['inv_mass'][0, 0] = weight
    data['compliance'][:] = softness
    data['iterations'] = iterations
    result = _run(data)
    tension = 1 / (1 + weight + 4 * softness)
    motion = np.zeros((1, 4, 3))
    motion[0, :2] = np.outer([weight, -1], axis) * tension
    assert result.predicted_position.tobytes() == data['position'].tobytes()
    reference_check(result.position, data['position'].astype(float) + motion)
    reference_check(result.velocity, 2 * motion)
    reference_check(result.multiplier, tension)
    reference_check(result.stretch, 1 + 4 * softness * tension)


@pytest.mark.parametrize('order', [[0, 1, 2], [1, 0, 2], [2, 0, 1]])
@pytest.mark.parametrize('fiber', [[3, -4], [-2, -1], [0, 7]])
def test_gradient_difference(dtype, order, fiber):
    uv = np.array([[1, -1], [3, 0], [0, 2]], dtype)[order]
    points = np.array([[0, 1, 2], [3, -1, 1], [-1, 2, 4]], dtype)[order]
    direction = np.array(fiber, dtype)
    stretch, gradient = _fiber_gradients(points, _fiber_coefficients(uv, direction))
    assert stretch.dtype == gradient.dtype == dtype

    def squared(vertices):
        affine = np.linalg.solve(np.column_stack((uv, np.ones(3))), vertices)
        tangent = fiber @ affine[:2]
        return (tangent @ tangent) / np.dot(fiber, fiber)

    length = np.sqrt(squared(points))
    difference = np.empty_like(points, float)
    for index in np.ndindex(points.shape):
        offset = np.zeros(points.shape)
        offset[index] = 2
        difference[index] = (squared(points + offset) - squared(points - offset)) / (8 * length)
    reference_check(stretch, length)
    reference_check(gradient, difference)


@pytest.mark.parametrize('mode', [
    'slack', 'limit', 'zero', 'collapsed', 'singular', 'fixed', 'off', 'padding', 'empty',
])
def test_reference_no_response(dtype, mode):
    data = _case(dtype, faces=int(mode != 'empty'))
    data['iterations'] = 3
    data['compliance'][:] = 0.25
    expected = 0
    if mode == 'slack':
        data['direction'][:] = [0, -5]
        expected = 0.75
    elif mode == 'limit':
        data['position'][0, 1, 0] = expected = 1
    elif mode == 'zero':
        data['direction'][:] = 0
    elif mode == 'collapsed':
        data['position'][0, 1] = 0
    elif mode == 'singular':
        data['material'][0, 0, 2] = [2, 0]
    elif mode == 'fixed':
        data['inv_mass'][0, :2] = 0
        data['position'][0, 0, 0] = -0.0
        expected = 2
    elif mode in ('off', 'padding'):
        if mode == 'off':
            data['constraint_valid'][:] = False
        else:
            data['valid'][0, 2] = False
            data['position'][0, 2] = np.nan
        for name in ('direction', 'material', 'compliance'):
            data[name][:] = np.nan
    result = _run(data)
    original = np.where(data['valid'][..., None], data['position'], 0)
    for field in (result.position, result.predicted_position):
        assert field.tobytes() == original.tobytes()
    for field in (result.velocity, result.multiplier):
        assert field.tobytes() == np.zeros_like(field).tobytes()
    assert result.stretch.tobytes() == np.full_like(result.stretch, expected).tobytes()


def test_direction_change(dtype):
    data = _case(dtype)
    data['inv_mass'][0, 0] = 0
    data['position'][0, 2, 1] = 1.5
    data['compliance'][:] = 0.25
    first = _run(data)
    np.testing.assert_array_equal(first.multiplier, [[0.5]])
    data.update(position=first.position, velocity=first.velocity)
    data['direction'][:] = [0, -4]
    second = _run(data)
    np.testing.assert_array_equal(second.multiplier, [[0.25]])
    np.testing.assert_array_equal(second.position[0, 1:3], [[1, 0, 0], [0, 1.25, 0]])
    np.testing.assert_array_equal(second.velocity[0, 1:3], [[-1, 0, 0], [0, -0.5, 0]])


def test_release_tension(dtype):
    data = _case(dtype, faces=2)
    data['inv_mass'][:] = [0, 1, 0, 0]
    data['position'][0, 1] = [1.25, 0, 0]
    data['position'][0, 3] = [-0.5, 0, 0]
    data['direction'][0, 1] = [0, 1]
    data['iterations'] = 2
    result = _run(data)
    # Both faces solve at node 1, so each face's change is halved, for the tension and the move alike (the plain sum
    # over-shoots a node with several faces, which diverges on a mesh; halving the move alone would soften a
    # compliant fiber). Round one: the full tensions 0.25 and 0.75 are halved to 0.125 and 0.375 and pull node 1 to
    # 1.25 - 0.5 = 0.75. Round two: face 0 at stretch 0.75 goes slack (target 0, change halved: tension 0.0625, the
    # node moves +0.0625) and face 1 at stretch 1.25 tightens to target 0.625 (tension 0.5, the node moves -0.125),
    # so node 1 ends at 0.6875.
    np.testing.assert_array_equal(result.multiplier, [[0.0625, 0.5]])
    np.testing.assert_array_equal(result.position[0, 1], [0.6875, 0, 0])
    np.testing.assert_array_equal(result.stretch, [[0.6875, 1.1875]])


def _replay(position, velocity, acceleration, timestep, inv_mass, valid, triangles, material,
            direction, compliance, constraint_valid, iterations):
    original = np.where(valid[..., None], position, 0).astype(float)
    moving = valid & (inv_mass > 0)
    predicted = original.copy()
    predicted[moving] += timestep * (velocity[moving].astype(float) + timestep * acceleration[moving].astype(float))
    projected = predicted.copy()
    tension = np.zeros(compliance.shape)
    stretch = np.zeros_like(tension)
    for env in range(len(position)):
        for iteration in range(iterations + 1):
            snapshot = projected[env].copy()
            # A face's change is scaled by the reciprocal of the largest solved-face count (slack ones included)
            # among its nodes, for the tension and the move alike: the plain sum over-shoots a node with several
            # faces, which diverges on a mesh, and scaling the move alone would soften a compliant fiber.
            moves = np.zeros_like(snapshot)
            counts = np.zeros(len(snapshot))
            rows = []
            for face, nodes in enumerate(triangles):
                if not constraint_valid[env, face] or not valid[env, nodes].all():
                    continue
                basis = np.column_stack((material[env, face], np.ones(3)))
                ray = direction[env, face].astype(float)
                sample = np.linalg.solve(basis.T, [*ray, 0]) / np.linalg.norm(ray)
                tangent = sample @ snapshot[nodes]
                length = stretch[env, face] = np.linalg.norm(tangent)
                if iteration == iterations:
                    continue
                gradients = np.outer(sample, tangent / length)
                mass = inv_mass[env, nodes].astype(float)
                response = mass @ np.sum(gradients**2, axis=1)
                if not response:
                    continue
                counts[nodes] += 1
                rows.append((face, nodes, length, gradients, mass, response))
            for face, nodes, length, gradients, mass, response in rows:
                alpha = float(compliance[env, face]) / timestep**2
                previous = tension[env, face]
                target = max(0, (response * previous + length - 1) / (response + alpha))
                change = (target - previous) / counts[nodes].max()
                tension[env, face] = previous + change
                for local, node in enumerate(nodes):
                    moves[node] -= change * mass[local] * gradients[local]
            projected[env] += moves
    recovered = np.zeros_like(original)
    recovered[moving] = (projected[moving] - original[moving]) / timestep
    return predicted, projected, recovered, tension, stretch


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 4])
def test_reference_shared_edge(dtype, count, iterations):
    data = _case(dtype, count, 2)
    rng = np.random.default_rng(490)
    data['iterations'] = iterations
    data['velocity'][:] = rng.uniform(-0.25, 0.25, (count, 4, 3))
    data['acceleration'][:] = rng.uniform(-0.125, 0.125, (count, 4, 3))
    data['inv_mass'][:] = [0, 0.5, 1, 2]
    data['direction'][:] = [[3, 2], [-1, 2]]
    data['direction'][1::3, 0] = [0, -2]
    data['direction'][2::3, 1] = [4, 1]
    data['material'][1::4, :, :, 0] += 0.25 * data['material'][1::4, :, :, 1]
    data['compliance'][:] = [0.125, 0.0625]
    data['constraint_valid'][3::5, 0] = False
    data['valid'][4::7, 3] = False
    data['inv_mass'][5::8, :] = 0
    for actual, expected in zip(_run(data), _replay(**data), strict=True):
        reference_check(actual, expected)


def _frame(count):
    chart = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], np.float32)
    position = np.tile(np.array([[-0., 0, 0], [2, 0, 0], [0, .75, 0], [1.5, 1.5, .5]], np.float32), (count, 1, 1))
    return dict(timestep=np.float32(.5), position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.ones((count, 4), np.float32),
                material=np.tile(chart[NODES], (count, 1, 1, 1)), triangles=NODES,
                direction=np.tile(np.array([[3, 0], [0, -2]], np.float32), (count, 1, 1)),
                compliance=np.zeros((count, 2), np.float32), valid=np.ones((count, 4), bool),
                constraint_valid=np.ones((count, 2), bool))


def kernel_check(data, iterations, result):
    reference = pbd_surface_fiber(**data, iterations=iterations)
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    for name, actual, expected in zip(SurfaceFiberStep._fields, result, reference, strict=True):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
        assert np.isfinite(actual).all(), name
        ratio = np.abs(actual.astype(float) - expected) / (LIMIT * (1 + np.abs(expected.astype(float))))
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        if expected.ndim == 3:
            assert actual[fixed].tobytes() == expected[fixed].tobytes(), name
        else:
            zero = expected == 0
            assert actual[zero].tobytes() == expected[zero].tobytes(), name
    assert (result.multiplier >= 0).all()


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from nki import _config
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.pbd.material.pbd_surface_fiber.kernel import BINDING, FiberModel, build

    compiled = request.param == 'trn2'
    if compiled:
        compiler = compiled_support.namespace()

    @lru_cache(None)
    def kernel_for(iterations):
        kernel = build(FiberModel(4, NODES, iterations))
        assert kernel.reads == BINDING.reads and kernel.writes == SurfaceFiberStep._fields
        assert 0 < kernel.sbuf_peak <= CAPACITY
        return kernel

    def launch(data, iterations=2):
        kernel = kernel_for(iterations)
        count = len(data['position'])
        inputs = {name: data[name] for name in kernel.reads}
        inputs['timestep'] = np.full(count, data['timestep'], np.float32)
        batches = []
        for args in kernel.batches(SimpleNamespace(nenv=count, **inputs)):
            if compiled:
                folder = tmp_path_factory.mktemp('fiber')
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                             simulate_compiled=True)
                assert neff and Path(neff).stat().st_size > 0
                assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
                stats = resources(folder)
                assert 0 < stats['sbuf_bytes_per_partition'] <= CAPACITY
                assert stats['instructions']['DMA'] >= len(kernel.reads) + len(kernel.writes)
            else:
                outputs = kernel.simulate_batch(*args)
            assert len(outputs) == 5
            for index, tile in enumerate(outputs):
                assert tile.shape == (128, 1, *((4, 3) if index < 3 else (2, 1)))
            batches.append(outputs)
        assert len(batches) == (count + 127) // 128
        fields = [np.concatenate(parts)[:count, 0] for parts in zip(*batches, strict=True)]
        result = SurfaceFiberStep(*fields[:3], fields[3][..., 0], fields[4][..., 0])
        kernel_check(data, iterations, result)
        return result

    return launch


def test_rebind_direction(run):
    data = _frame(1)
    data['inv_mass'][0, 0] = 0
    data['constraint_valid'][0, 1] = False
    data['compliance'][:] = .25
    first = run(data)
    data['direction'][:] = [0, -4]
    second = run(data)
    assert first.multiplier[0, 0] == .5 and second.multiplier[0, 0] == 0
    np.testing.assert_array_equal(second.position, data['position'])
    with pytest.raises(AssertionError, match='position'):
        kernel_check(data, 2, first)


def test_release(run):
    data = _frame(1)
    data['inv_mass'][:] = [0, 1, 0, 0]
    # Both faces solve at node 1, so each face's change is halved, for the tension and the move alike: from 1.125
    # node 1 reaches 0.75 in round one (tensions 0.125 / 2 and 0.625 / 2), where face 0 releases with margin
    # (0.0625 - 0.25 < 0): its target is exactly 0, so round two halves its tension exactly, while face 1 tightens.
    data['position'][0, 1] = [1.125, 0, 0]
    data['position'][0, 3] = [-.5, 0, 0]
    first = run(data, 1)
    result = run(data)
    assert 0 < result.multiplier[0, 0] == first.multiplier[0, 0] / 2
    assert result.multiplier[0, 1] > first.multiplier[0, 1] > 0
    assert result.stretch[0, 0] < 1 < result.stretch[0, 1]


def test_zero_rounds(run):
    data = _frame(7)
    data['velocity'][:, 1] = [1, -1, .25]
    data['acceleration'][:, 1] = [2, 0, 1]
    data['inv_mass'][:, 1] = .125
    result = run(data, 0)
    np.testing.assert_array_equal(result.position, result.predicted_position)
    np.testing.assert_array_equal(result.multiplier, 0)
    np.testing.assert_array_equal(result.velocity[0, 1], [2, -1, .75])


def test_kernel_no_response(run):
    data = _frame(7)
    data['constraint_valid'][:, 1] = False
    data['material'][0, 0, 2] = [2, 0]
    data['direction'][1, 0] = 0
    data['position'][2, 1] = 0
    data['inv_mass'][3] = 0
    data['constraint_valid'][4, 0] = False
    data['valid'][5, 2] = False
    data['position'][5, 2] = np.nan
    data['inv_mass'][5, 2] = np.nan
    for name in ('direction', 'material', 'compliance'):
        data[name][4:6] = np.nan
    data['position'][6, 1, 0] = .5
    result = run(data)
    np.testing.assert_array_equal(result.stretch[:, 0], [0, 0, 0, 2, 0, 0, .5])
    np.testing.assert_array_equal(result.multiplier, 0)
    assert result.position.tobytes() == result.predicted_position.tobytes()
    reference = pbd_surface_fiber(**data, iterations=2)
    for field, expected in zip(result, reference, strict=True):
        assert field.tobytes() == expected.tobytes()


@pytest.mark.parametrize(('count', 'iterations'), [(1, 1), (7, 3), (129, 2)])
def test_kernel_shared_edge(run, count, iterations):
    data = _frame(count)
    rng = np.random.default_rng(149)
    data['position'] += rng.uniform(-.2, .2, data['position'].shape).astype(np.float32)
    data['velocity'][:] = rng.uniform(-.3, .3, data['velocity'].shape)
    data['acceleration'][:] = rng.uniform(-.4, .4, data['acceleration'].shape)
    data['direction'][:] = rng.uniform(-2, 2, data['direction'].shape)
    data['material'][:] = data['material'] @ np.array([[.8, .25], [.125, -.875]], np.float32)
    data['compliance'][:] = rng.uniform(.01, .25, data['compliance'].shape)
    data['inv_mass'][:] = [0, .5, 2, 1]
    result = run(data, iterations)
    assert result.multiplier.max() > 0
    if count > 128:
        assert not np.array_equal(result.position[0], result.position[-1])


def test_rank_one(run):
    data = _frame(7)
    data['position'][:, :, 1:] = 0
    data['direction'][:, 0] = [-3, 4]
    data['compliance'][:] = .125
    result = run(data)
    assert (result.stretch[:, 0] > 0).all()
    assert (result.multiplier[:, 0] > 0).all()


def test_direction_scale(run):
    data = _frame(7)
    data['timestep'] = np.float32(.25)
    data['direction'][:, 0] = [4, -3]
    data['direction'][:, 0] *= np.exp2(np.arange(-90, 91, 30, dtype=np.float32))[:, None]
    data['material'][1::2] += [2, -3]
    data['compliance'][:] = .125
    result = run(data)
    assert (result.multiplier[:, 0] > 0).all()
    np.testing.assert_allclose(result.position[1:], np.broadcast_to(result.position[0], (6, 4, 3)),
                               rtol=LIMIT, atol=LIMIT)
