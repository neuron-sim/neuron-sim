"""Independent area differences and scalar Jacobi step checks of the reference, then physical NKI and
compiler-simulated area steps of the kernel compared with the float32 reference.
"""

import math
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.core.pbd_area_step.reference import _area_gradients, pbd_area_step
from tests.support import compiled
from tests.support import fixtures as testing
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _area_squared(points):
    first, second, third = points
    left, right = second - first, third - first
    return ((left @ left) * (right @ right) - (left @ right)**2) / 4


@pytest.mark.parametrize('order', [[0, 1, 2], [2, 0, 1], [1, 0, 2]])
@pytest.mark.parametrize('tip', [[0, 2, 0], [0, 3, 4], [2, 0, -4]])
def test_area_gradient_difference(dtype, order, tip):
    """Area squared is quadratic in each coordinate, so unit differences are exact."""
    points = np.array([[0, 0, 0], [4, 0, 0], tip])[order] + [1, -2, 3]
    expected = math.sqrt(_area_squared(points))
    steps = np.eye(9, dtype=int).reshape(9, 3, 3)
    differences = [_area_squared(points + step) - _area_squared(points - step) for step in steps]
    gradient = np.reshape(differences, (3, 3)) / (4 * expected)
    area, actual = _area_gradients(points.astype(dtype))
    assert area.dtype == dtype and area == expected
    np.testing.assert_array_equal(actual, gradient.astype(dtype), strict=True)


def _reference(timestep, position, velocity, acceleration, inv_mass, rest_area,
               triangles, valid, constraint_valid, iterations):
    original = position.astype(float)
    predicted = np.zeros_like(original)
    for env, node in np.ndindex(valid.shape):
        if valid[env, node]:
            predicted[env, node] = original[env, node]
            if inv_mass[env, node] > 0:
                predicted[env, node] += (timestep * velocity[env, node].astype(float)
                                         + timestep**2 * acceleration[env, node].astype(float))
    final = predicted.copy()
    for env, current in enumerate(final):
        for _ in range(iterations):
            # Each face's step is scaled by the reciprocal of the largest solved-face count among its corners:
            # the plain sum over-shoots a node with several faces, which diverges on a triangle mesh, and one scale
            # per face keeps its correction momentum-balanced.
            moves = np.zeros_like(current)
            counts = np.zeros(len(current))
            rows = []
            for face, nodes in enumerate(triangles):
                if not constraint_valid[env, face] or not all(valid[env, nodes]):
                    continue
                points = current[nodes]
                area = math.sqrt(_area_squared(points))
                if not area:
                    continue
                gradients = []
                for corner in range(3):
                    base = points[corner - 1]
                    edge = points[corner - 2] - base
                    offset = points[corner] - base
                    gradients.append(((edge @ edge) * offset - (edge @ offset) * edge) / (4 * area))
                pairs = list(zip(nodes, gradients, strict=True))
                response = sum(inv_mass[env, node] * (grad @ grad) for node, grad in pairs)
                if response:
                    counts[nodes] += 1
                    rows.append((face, nodes, pairs, area, response))
            for face, nodes, pairs, area, response in rows:
                step = (area - rest_area[env, face]) / response / counts[nodes].max()
                for node, grad in pairs:
                    moves[node] -= step * inv_mass[env, node] * grad
            current += moves
    recovered = np.zeros_like(final)
    moving = valid & (inv_mass > 0)
    recovered[moving] = (final[moving] - original[moving]) / timestep
    return predicted, final, recovered


def _inputs(dtype, nenv=1):
    position = np.tile(np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [1, -1, 1]], dtype), (nenv, 1, 1))
    return dict(timestep=0.25, position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.tile(np.array([1, 2, 3, 0.5], dtype), (nenv, 1)),
                triangles=np.array([[0, 1, 2], [1, 0, 3]], np.int32),
                rest_area=np.tile(np.array([0.75, 1.75], dtype), (nenv, 1)),
                valid=np.ones((nenv, 4), bool), constraint_valid=np.ones((nenv, 2), bool), iterations=1)


def _check(inputs):
    expected = _reference(**inputs)
    snapshots = {key: value.copy() for key, value in inputs.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        result = pbd_area_step(**inputs)
    for key, snapshot in snapshots.items():
        np.testing.assert_array_equal(inputs[key], snapshot, strict=True)
    for field, actual, target in zip(('qpos', 'qpos', 'qvel'), result, expected, strict=True):
        testing.assert_fields({field: actual}, {field: target}, 'integrate_euler', dtype=inputs['position'].dtype)
    stationary = ~inputs['valid'] | (inputs['inv_mass'] == 0)
    np.testing.assert_array_equal(result.velocity[stationary], 0)
    np.testing.assert_array_equal(result.position[stationary], expected[0][stationary])
    assert not np.shares_memory(result.predicted_position, result.position)
    return result


@pytest.mark.parametrize('target', [0, 0.5, 1, 2])
@pytest.mark.parametrize('weights', [[1, 2, 3], [0, 1, 0], [0, 0, 0]])
def test_single_projection(dtype, target, weights):
    inputs = _inputs(dtype)
    inputs['constraint_valid'][0, 1] = False
    inputs['rest_area'][0] = [target, np.nan]
    inputs['inv_mass'][0, :3] = weights
    result = _check(inputs)
    if target == 1 or not any(weights):
        np.testing.assert_array_equal(result.position, inputs['position'])


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('rounds, timestep', [(0, 0.5), (1, 0.125), (4, 0.25)])
def test_reference_shared_edge(dtype, nenv, rounds, timestep):
    inputs = _inputs(dtype, nenv)
    inputs.update(iterations=rounds, timestep=timestep)
    rng = np.random.default_rng(9009)
    for name in ('velocity', 'acceleration'):
        inputs[name][:] = rng.uniform(-0.25, 0.25, inputs[name].shape)
    inputs['inv_mass'][1::3, 1] = 0
    inputs['constraint_valid'][2::4, 0] = False
    inputs['rest_area'][-1, 1] = 1.25
    _check(inputs)


def test_rotated_reversed_faces(dtype):
    inputs = _inputs(dtype)
    rotation = np.array([[0, 0.6, 0.8], [1, 0, 0], [0, 0.8, -0.6]], dtype)
    inputs['position'] = inputs['position'] @ rotation + dtype(0.5)
    inputs['triangles'] = inputs['triangles'][:, ::-1]
    inputs['iterations'] = 3
    _check(inputs)


@pytest.mark.parametrize('case', ['collinear', 'repeated', 'padding', 'disabled', 'empty'])
def test_invalid_faces(dtype, case):
    inputs = _inputs(dtype)
    inputs['iterations'] = 3
    if case == 'collinear':
        inputs['position'][0, 2] = [1, 0, 0]
        inputs['constraint_valid'][0, 1] = False
    elif case == 'repeated':
        inputs['triangles'][0] = [2, 2, 1]
    elif case == 'padding':
        inputs['valid'][0, 2] = False
        inputs['position'][0, 2] = inputs['inv_mass'][0, 2] = np.nan
        inputs['rest_area'][0, 0] = np.nan
    elif case == 'disabled':
        inputs['constraint_valid'].fill(False)
    else:
        inputs.update(triangles=np.empty((0, 3), int), rest_area=np.empty((1, 0), dtype),
                      constraint_valid=np.empty((1, 0), bool))
    _check(inputs)


def _nan_next_to_fixed(clean):
    """Node 0 fixed; NaN node 3 in row 0 (face 1 disabled) and row 1 (face 1 enabled, so unsolved)."""
    clean['iterations'] = 2
    clean['inv_mass'][:, 0] = 0
    clean['constraint_valid'][0, 1] = False
    frame = {key: value.copy() if isinstance(value, np.ndarray) else value for key, value in clean.items()}
    frame['position'][:2, 3] = np.nan
    return frame


def test_nan_node_keeps_fixed_neighbours(dtype):
    """Disabled and unsolved faces contribute nothing, even next to a NaN node."""
    clean = _inputs(dtype, 3)
    inputs = _nan_next_to_fixed(clean)
    expected = pbd_area_step(**clean)
    with np.errstate(invalid='ignore'):
        result = pbd_area_step(**inputs)
    np.testing.assert_array_equal(result.position[:2, 0], inputs['position'][:2, 0], strict=True)
    assert np.isfinite(result.position[:2, :3]).all() and np.isfinite(result.velocity[:2, :3]).all()
    for actual, target in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual[0, :3], target[0, :3], strict=True)
        np.testing.assert_array_equal(actual[2], target[2], strict=True)


@pytest.mark.parametrize('key, value', [('iterations', -1), ('iterations', 1.5), ('iterations', True),
                                        ('timestep', 0), ('timestep', np.inf), ('triangles', np.array([[0, 1, 4]]))])
def test_invalid_inputs(dtype, key, value):
    inputs = _inputs(dtype)
    inputs[key] = value
    with pytest.raises(ValueError):
        pbd_area_step(**inputs)


@pytest.mark.parametrize('target', [-1, np.nan, np.inf])
def test_invalid_active_area(dtype, target):
    inputs = _inputs(dtype)
    inputs['rest_area'][0, 1] = target
    with pytest.raises(ValueError, match='rest areas'):
        pbd_area_step(**inputs)


def _frame(nenv=1, iterations=1):
    position = np.tile(np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [1, -1, 1]], np.float32), (nenv, 1, 1))
    return dict(timestep=0.25, position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.tile(np.array([1, 2, 3, .5], np.float32), (nenv, 1)),
                valid=np.ones((nenv, 4), bool), triangles=np.array([[0, 1, 2], [1, 0, 3]], np.int32),
                rest_area=np.tile(np.array([.75, 1.75], np.float32), (nenv, 1)),
                constraint_valid=np.ones((nenv, 2), bool), iterations=iterations)


def _compiled(frame, tmp_path, monkeypatch):
    from nki import _config

    from neuron_sim.pbd.core.pbd_area_step import kernel as device
    from neuron_sim.runtime.conv import CAPACITY

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    tools = compiled.namespace()
    nenv, particles = frame['valid'].shape
    kernel = device.build(frame['triangles'], particles, frame['iterations'])
    assert 0 < kernel.sbuf_peak <= CAPACITY
    data = SimpleNamespace(nenv=nenv, **frame)
    data.timestep = np.full((nenv, 3), frame['timestep'], np.float32)
    batches = []
    # One test may compile several frames into its tmp_path: each call takes its own folder.
    run = Path(tempfile.mkdtemp(prefix='compiled-', dir=tmp_path))
    for index, args in enumerate(kernel.batches(data)):
        folder = run / str(index)
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= CAPACITY
        assert 0 < report['instructions']['DMA'] <= kernel.instructions['DMA']
        assert len(outputs) == 3
        for tile in outputs:
            assert tile.shape == (128, 1, particles, 3) and tile.dtype == np.float32
        batches.append(outputs)
    assert len(batches) == (nenv + 127) // 128
    return device.AreaStep(*(np.concatenate(parts)[:nenv, 0] for parts in zip(*batches, strict=True)))


def _compare(name, actual, expected, exact):
    assert actual.dtype == expected.dtype == np.float32 and actual.shape == expected.shape
    np.testing.assert_array_equal(actual[exact], expected[exact], strict=True)
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(np.isfinite(actual), finite)
    np.testing.assert_array_equal(actual[~finite], expected[~finite], strict=True)
    ratio = np.zeros(expected.shape, np.float64)
    target = expected[finite].astype(np.float64)
    ratio[finite] = np.abs(actual[finite] - target) / (1 + np.abs(target))
    env, node, axis = np.unravel_index(ratio.argmax(), ratio.shape)
    summary = f'{name} ratio={ratio.max():.12g} env={env} node={node} axis={axis}'
    assert ratio.max() <= 16 * np.finfo(np.float32).eps, summary


@pytest.fixture(params=[pytest.param('level1', marks=pytest.mark.simulator),
                        pytest.param('level2', marks=pytest.mark.compiled)])
def check(request, tmp_path, monkeypatch):
    from neuron_sim.pbd.core.pbd_area_step import kernel as device

    def run(frame, *, stationary=False):
        snapshots = {key: value.copy() for key, value in frame.items() if isinstance(value, np.ndarray)}
        with np.errstate(invalid='ignore'):
            expected = pbd_area_step(**frame)
            actual = (device.pbd_area_step(**frame) if request.param == 'level1'
                      else _compiled(frame, tmp_path, monkeypatch))
        for key, snapshot in snapshots.items():
            np.testing.assert_array_equal(frame[key], snapshot, strict=True)
        exact = ~frame['valid'] | (frame['inv_mass'] == 0)
        untouched = np.ones_like(exact)
        for face, vertices in enumerate(frame['triangles']):
            active = frame['constraint_valid'][:, face] & frame['valid'][:, vertices].all(axis=1)
            untouched[:, vertices] &= ~active[:, None]
        exact |= untouched | stationary | (frame['iterations'] == 0)
        for name, result, reference in zip(expected._fields, actual, expected, strict=True):
            _compare(name, result, reference, exact)
        assert not np.shares_memory(actual.position, actual.predicted_position)
        if stationary:
            np.testing.assert_array_equal(actual.position, actual.predicted_position, strict=True)
        return actual

    return run


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 4])
def test_kernel_shared_edge(check, nenv, iterations):
    frame = _frame(nenv, iterations)
    rng = np.random.default_rng(9009)
    for name in ('velocity', 'acceleration'):
        frame[name][:] = rng.uniform(-.25, .25, frame[name].shape)
    frame['inv_mass'][1::3, 1] = 0
    frame['constraint_valid'][2::4, 0] = False
    frame['rest_area'][-1, 1] = 1.25
    actual = check(frame, stationary=not iterations)
    if iterations:
        assert np.any(actual.position[-1, 0] != actual.predicted_position[-1, 0])


@pytest.mark.parametrize('rest', [0, .5, 1, 2])
@pytest.mark.parametrize('weights', [(1, 2, 3), (0, 1, 0)])
def test_single_face(check, rest, weights):
    frame = _frame()
    frame['triangles'] = frame['triangles'][:1]
    frame['constraint_valid'] = np.ones((1, 1), bool)
    frame['rest_area'] = np.array([[rest]], np.float32)
    frame['inv_mass'][0, :3] = weights
    result = check(frame, stationary=rest == 1)
    if weights[0] == 0:
        np.testing.assert_array_equal(result.position[0, 1], [2 * rest, 0, 0])


@pytest.mark.parametrize('case', ['collinear', 'repeated', 'fixed', 'disabled', 'padding', 'empty'])
def test_no_response(check, case):
    frame = _frame(7, 2)
    frame['constraint_valid'][:, 1] = False
    if case == 'collinear':
        frame['position'][:, 2] = [1, 0, 0]
    elif case == 'repeated':
        frame['triangles'][0] = [2, 2, 1]
    elif case == 'fixed':
        frame['inv_mass'][:, :3] = 0
        frame['velocity'][:, :3] = np.nan
    elif case == 'disabled':
        frame['constraint_valid'][:] = False
        frame['rest_area'][:] = np.nan
        frame['acceleration'][:] = .5
    elif case == 'padding':
        frame['valid'][:, 2] = False
        frame['position'][:, 2] = frame['inv_mass'][:, 2] = np.nan
        frame['rest_area'][:, 0] = np.nan
    else:
        frame['triangles'] = frame['triangles'][:0]
        for name in ('constraint_valid', 'rest_area'):
            frame[name] = frame[name][:, :0]
    check(frame, stationary=True)


def test_reversed_rotated(check):
    frame = _frame(7, 3)
    frame['triangles'] = frame['triangles'][:, ::-1]
    frame['position'] = frame['position'] @ np.array([[0, .6, .8], [1, 0, 0], [0, .8, -.6]], np.float32) + .5
    frame['timestep'] = .3
    check(frame)


def test_three_incident_faces(check):
    frame = _frame(7, 3)
    frame['triangles'] = np.array([[0, 1, 2], [1, 0, 3], [3, 2, 0]], np.int64)
    frame['rest_area'] = np.tile(np.array([1.25, 1.5, .625], np.float32), (7, 1))
    frame['constraint_valid'] = np.ones((7, 3), bool)
    frame['constraint_valid'][1::2, 1] = False
    frame['rest_area'][1::2, 1] = np.nan
    frame['inv_mass'][2::3, 0] = 0
    check(frame)


def test_nonfinite_isolation(check):
    frame = _frame(7, 2)
    frame['position'][1, 2, 0] = np.nan
    frame['position'][3, 3, 1] = np.inf
    frame['velocity'][5, 0, 2] = -np.inf
    result = check(frame)
    np.testing.assert_array_equal(np.flatnonzero(~np.isfinite(result.position).all(axis=(1, 2))), [1, 3, 5])


def test_nan_node_keeps_fixed_neighbours_on_device(check):
    clean = _frame(3)
    frame = _nan_next_to_fixed(clean)
    expected = check(clean)
    result = check(frame)
    np.testing.assert_array_equal(result.position[:2, 0], frame['position'][:2, 0], strict=True)
    assert np.isfinite(result.position[:2, :3]).all()
    for actual, target in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual[0, :3], target[0, :3], strict=True)
        np.testing.assert_array_equal(actual[2], target[2], strict=True)
