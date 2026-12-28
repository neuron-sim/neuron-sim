"""Independent affine sampling, dense XPBD replay and material symmetry checks.

The kernel cases exercise the same resident step in NKI and compiled trn2 simulation.
"""

from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.material.pbd_surface_fiber.reference import _fiber_coefficients, _fiber_gradients
from neuron_sim.pbd.material.pbd_woven_response.reference import pbd_woven_response
from neuron_sim.pbd.material.pbd_woven_response.reference import pbd_woven_response as reference


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, count=1, faces=1):
    triangles = np.array([[0, 1, 2], [3, 2, 1]], np.int32)[:faces]
    uv = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype)
    position = np.tile(np.array([[0, 0, 0], [1.5, 0, 0], [0, .625, 0], [1.375, .75, .25]], dtype), (count, 1, 1))
    shape = (count, faces)
    return dict(timestep=.5, position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                inv_mass=np.tile(np.array([.75, 1, .5, 0], dtype), (count, 1)), valid=np.ones((count, 4), bool),
                triangles=triangles, material=np.tile(uv[triangles], (count, 1, 1, 1)),
                direction=np.tile(np.eye(2, dtype=dtype), (*shape, 1, 1)),
                tension_compliance=np.tile(np.array([.125, .375], dtype), (*shape, 1)),
                compression_compliance=np.tile(np.array([.5, .25], dtype), (*shape, 1)),
                cross_compliance=np.full(shape, .0625, dtype), constraint_valid=np.ones(shape, bool), iterations=1)


def _run(data):
    before = {key: value.tobytes() for key, value in data.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        result = pbd_woven_response(**data)
    for key, content in before.items():
        assert data[key].tobytes() == content
    for name, field in result._asdict().items():
        assert field.dtype == (np.int8 if name == 'branch' else data['position'].dtype)
        per_axis = name in ('branch', 'stretch', 'multiplier')
        assert field.shape == data['tension_compliance' if per_axis else 'position'].shape
        assert np.isfinite(field).all()
    stationary = ~data['valid'] | (data['inv_mass'] == 0)
    original = np.where(data['valid'][..., None], data['position'], 0)
    for field in (result.predicted_position, result.position):
        assert field[stationary].tobytes() == original[stationary].tobytes()
    assert result.velocity[stationary].tobytes() == np.zeros_like(original[stationary]).tobytes()
    return result


def reference_check(actual, expected):
    reference = np.asarray(expected, float)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + abs(reference))
    ratio = np.max(abs(actual.astype(float) - reference) / bound)
    assert ratio <= 1


def _dense(data):
    dt = data['timestep']
    original = data['position'].astype(float)
    dynamic = data['inv_mass'] > 0
    speed = data['velocity'].astype(float) + dt * data['acceleration'].astype(float)
    predicted = original + np.where(dynamic[..., None], dt * speed, 0)
    current = predicted.copy()
    multiplier = np.zeros_like(data['tension_compliance'], float)
    branch = np.zeros_like(multiplier, np.int8)
    stretch = np.zeros_like(multiplier)
    threshold_count = 0
    for env, nodes in enumerate(current):
        for iteration in range(data['iterations'] + 1):
            # Both axes of a face are one joint solve; their changes are scaled by the reciprocal of the largest
            # face count among the face's nodes, for the multipliers and the motion alike: the plain sum over-shoots
            # a node with several faces, which diverges on a mesh, and scaling the motion alone would soften a
            # compliant face. Every face of these cases has a regular block, so every face counts.
            motion = np.zeros_like(nodes)
            counts = np.zeros(len(nodes))
            np.add.at(counts, data['triangles'], 1)
            for face, indices in enumerate(data['triangles']):
                key = env, face
                chart = np.column_stack((data['material'][key], np.ones(3)))
                directions = data['direction'][key].astype(float)
                directions /= np.linalg.norm(directions, axis=1, keepdims=True)
                basis = np.linalg.solve(chart, np.eye(3))[:2]
                tangent = directions @ basis @ nodes[indices]
                lengths = np.linalg.norm(tangent, axis=1)
                stretch[key] = lengths
                if iteration == data['iterations']:
                    continue
                threshold_count += np.count_nonzero(abs(lengths - 1) < 32 * np.finfo(data['position'].dtype).eps)
                jacobian = np.array([np.kron(row @ basis, vector / length) for row, vector, length in
                                     zip(directions, tangent, lengths, strict=True)])
                mass = np.diag(np.repeat(data['inv_mass'][env, indices].astype(float), 3))
                alpha = np.full((2, 2), data['cross_compliance'][key], float)
                for axis, length in enumerate(lengths):
                    branch[key][axis] = -1 if length < 1 else 1
                    field = 'compression_compliance' if length < 1 else 'tension_compliance'
                    alpha[axis, axis] = data[field][key][axis]
                alpha /= dt**2
                block = jacobian @ mass @ jacobian.T + alpha
                change = np.linalg.solve(block, -(lengths - 1 + alpha @ multiplier[key])) / counts[indices].max()
                multiplier[key] += change
                motion[indices] += (mass @ jacobian.T @ change).reshape(3, 3)
            nodes += motion
    assert threshold_count == 0
    return predicted, current, (current - original) / dt, multiplier, branch, stretch


def _compare(data):
    result = _run(data)
    for actual, expected in zip(result, _dense(data), strict=True):
        if actual is result.branch:
            np.testing.assert_array_equal(actual, expected)
        else:
            reference_check(actual, expected)
    return result


@pytest.mark.parametrize('count,iterations', [(1, 0), (7, 1), (129, 4)])
@pytest.mark.parametrize('cross', [-.0625, 0, .0625])
def test_shared_dense(dtype, count, iterations, cross):
    data = _case(dtype, count, 2)
    data['iterations'] = iterations
    data['cross_compliance'][:] = cross
    data['material'][..., 1] += .25 * data['material'][..., 0]
    data['direction'][:] = [[4, 1], [1, 5]]
    data['direction'][1::2] = [[1, 5], [4, 1]]
    data['velocity'][:, 1, 2] = np.linspace(-.125, .125, count)
    data['acceleration'][:, :, 1] = -.125
    result = _compare(data)
    if iterations == 1:
        np.testing.assert_array_equal(result.branch[:2, 0], [[1, -1], [-1, 1]])
    data['direction'] = data['direction'][..., ::-1, :]
    for name in ('tension_compliance', 'compression_compliance'):
        data[name] = data[name][..., ::-1]
    swapped = _compare(data)
    for index, (first, second) in enumerate(zip(result, swapped, strict=True)):
        np.testing.assert_array_equal(first, second if index < 3 else second[..., ::-1])


@pytest.mark.parametrize('order', [[0, 1, 2], [2, 1, 0], [1, 2, 0]])
def test_gradient_difference(order):
    chart = np.array([[1., 0], [3, 1], [1, 2]])[order]
    points = np.array([[1., -1, 0], [2, 3, 1], [0, 2, 4]])[order]
    directions = np.array([[3., -4], [0, 2]])
    coefficients = _fiber_coefficients(chart[None], directions)
    stretch, gradient = _fiber_gradients(points[None], coefficients)

    def squared(vertices):
        affine = np.linalg.solve(np.column_stack((chart, np.ones(3))), vertices)
        return ((directions @ affine[:2])**2).sum(axis=1) / (directions**2).sum(axis=1)

    lengths = np.sqrt(squared(points))
    difference = np.empty((2, 3, 3))
    for index in np.ndindex(points.shape):
        offset = np.zeros_like(points)
        offset[index] = 2
        difference[:, *index] = (squared(points + offset) - squared(points - offset)) / (8 * lengths)
    reference_check(stretch, lengths)
    reference_check(gradient, difference)


@pytest.mark.parametrize('axis', [0, 1])
@pytest.mark.parametrize('mode', ['mask', 'zero', 'collapse', 'fixed'])
def test_one_direction(dtype, axis, mode):
    data = _case(dtype)
    data['iterations'] = 3
    data['inv_mass'][0, 0] = 0
    other = 1 - axis
    if mode == 'mask':
        data['direction_valid'] = np.ones((1, 1, 2), bool)
        data['direction_valid'][0, 0, other] = False
        data['direction'][0, 0, other] = np.nan
        data['cross_compliance'][:] = np.nan
    elif mode == 'zero':
        data['direction'][0, 0, other] = 0
    elif mode == 'collapse':
        data['position'][0, other + 1] = 0
    else:
        data['inv_mass'][0, other + 1] = 0
    result = _run(data)
    expected = np.zeros(2)
    expected[axis] = [-.5 / 1.5, .375 / 1.5][axis]
    reference_check(result.multiplier, expected)
    motion = np.zeros_like(data['position'], float)
    motion[0, axis + 1, axis] = expected[axis] * [1, .5][axis]
    reference_check(result.position, data['position'] + motion)
    reference_check(result.velocity, motion * 2)
    np.testing.assert_array_equal(result.branch[0, 0], [[1, 0], [0, -1]][axis])


@pytest.mark.parametrize('mode', ['singular', 'fixed', 'disabled', 'padding', 'empty', 'rank'])
def test_no_response(dtype, mode):
    data = _case(dtype, faces=int(mode != 'empty'))
    if mode == 'singular':
        data['material'][0, 0, 2] = [2, 0]
    elif mode == 'fixed':
        data['inv_mass'][:] = 0
    elif mode == 'disabled':
        data['constraint_valid'][:] = False
        data['material'][:] = np.nan
    elif mode == 'padding':
        data['valid'][0, 1] = False
        data['position'][0, 1] = np.nan
    elif mode == 'rank':
        data['direction'][:] = [1, 0]
        for name in ('tension_compliance', 'compression_compliance', 'cross_compliance'):
            data[name][:] = 0
    result = _run(data)
    original = np.where(data['valid'][..., None], data['position'], 0)
    assert result.position.tobytes() == result.predicted_position.tobytes() == original.tobytes()
    for field in (result.velocity, result.multiplier, result.branch):
        assert field.tobytes() == np.zeros_like(field).tobytes()
    if mode not in ('fixed', 'rank'):
        assert not result.stretch.any()


@pytest.mark.parametrize('field,value', [('tension_compliance', -1), ('compression_compliance', np.inf),
                                         ('cross_compliance', np.nan), ('cross_compliance', -.1875),
                                         ('direction', np.nan), ('material', np.inf), ('inv_mass', -1)])
def test_invalid(dtype, field, value):
    data = _case(dtype, 7)
    data[field][-1] = value
    with pytest.raises(ValueError):
        pbd_woven_response(**data)


def test_unused_combination(dtype):
    data = _case(dtype)
    data['compression_compliance'][0, 0, 0] = .0078125
    with pytest.raises(ValueError, match='semidefinite'):
        pbd_woven_response(**data)


def test_reference_branch_change(dtype):
    data = _case(dtype)
    data['position'][0, 1, 0] = 1.03125
    data['inv_mass'][0, 0] = 0
    data['cross_compliance'][:] = .125
    first = _compare(data)
    assert first.branch[0, 0, 0] == 1 and first.stretch[0, 0, 0] < 1
    data['iterations'] = 2
    second = _compare(data)
    assert second.branch[0, 0, 0] == -1


@pytest.mark.parametrize('cross', [-.25, 0, .25])
def test_semidefinite(dtype, cross):
    data = _case(dtype)
    data['tension_compliance'][:] = abs(cross)
    data['compression_compliance'][:] = abs(cross)
    data['cross_compliance'][:] = cross
    _compare(data)


def kernel_check(data, result):
    expected = reference(**data)
    if data['iterations']:
        before = reference(**dict(data, iterations=data['iterations'] - 1))
        near = (expected.branch != 0) & (abs(before.stretch - 1) < 32 * np.finfo(np.float32).eps)
        assert near.sum() <= .01 * near.size
    for name, actual, target in zip(expected._fields, result, expected, strict=True):
        assert actual.shape == target.shape and actual.dtype == target.dtype
        if name == 'branch':
            np.testing.assert_array_equal(actual, target)
            continue
        ratio = abs(actual.astype(float) - target) / (16 * np.finfo(np.float32).eps * (1 + abs(target.astype(float))))
        assert ratio.max(initial=0) <= 1, name
    stationary = ~data['valid'] | (data['inv_mass'] == 0)
    for actual, target in zip(result[:3], expected[:3], strict=True):
        assert actual[stationary].tobytes() == target[stationary].tobytes()
    silent = (expected.branch == 0) & (expected.multiplier == 0)
    assert result.multiplier[silent].tobytes() == expected.multiplier[silent].tobytes()
    zero = expected.stretch == 0
    assert result.stretch[zero].tobytes() == expected.stretch[zero].tobytes()


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.pbd.material.pbd_woven_response import kernel as woven

    launches = count()
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        from tests.support.compiled import compile_trn2, instruction_counts

    def execute(data, kernel=None):
        model, packed = woven.prepare(**data)
        if kernel is None:
            kernel = woven.build(model)
        assert kernel.sbuf_peak <= 212984
        batches = []
        for args in kernel.batches(packed):
            if request.param == 'nki':
                physical = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / str(next(launches))
                folder.mkdir()
                neff, physical = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                instruction_counts(folder)
            assert len(physical) == 6 and all(array.shape[:2] == (128, 1) for array in physical)
            assert physical[4].dtype == np.int32 and np.isin(physical[4], [-1, 0, 1]).all()
            batches.append(physical)
        assert len(batches) == (packed.nenv + 127) // 128
        arrays = [np.concatenate(parts)[:packed.nenv, 0] for parts in zip(*batches, strict=True)]
        arrays[4] = arrays[4].astype(np.int8)
        result = woven.WovenResponseStep(*arrays)
        kernel_check(data, result)
        return result, kernel

    return execute


def test_mixed_and_swapped(run):
    data = _case(np.float32)
    first, kernel = run(data)
    np.testing.assert_array_equal(first.branch[0, 0], [1, -1])
    data['direction'] = data['direction'][..., ::-1, :]
    for name in ('tension_compliance', 'compression_compliance'):
        data[name] = data[name][..., ::-1]
    swapped, _ = run(data, kernel)
    for index, (left, right) in enumerate(zip(first, swapped, strict=True)):
        np.testing.assert_array_equal(left, right if index < 3 else right[..., ::-1])


def test_dynamic_material_and_masks(run):
    data = _case(np.float32, 7, 2)
    data['iterations'] = 2
    coupled, kernel = run(data)
    data['cross_compliance'].fill(0)
    uncoupled, _ = run(data, kernel)
    assert np.max(abs(coupled.position - uncoupled.position)) > .01
    data['material'][..., 1] += .25 * data['material'][..., 0]
    data['direction'][:] = [[4, 1], [1, 5]]
    data['tension_compliance'] *= 2
    data['compression_compliance'] *= .5
    data['cross_compliance'][:] = -.0625
    data['direction_valid'] = np.ones((7, 2, 2), bool)
    data['direction_valid'][::2, :, 0] = False
    data['constraint_valid'][1::2, 0] = False
    data['valid'][3, 2] = False
    run(data, kernel)


def test_shared_tail(run):
    data = _case(np.float32, 129, 2)
    data['iterations'] = 4
    data['material'][..., 1] += .25 * data['material'][..., 0]
    data['direction'][:] = [[4, 1], [1, 5]]
    data['direction'][1::2] = [[1, 5], [4, 1]]
    data['velocity'][:, 1, 2] = np.linspace(-.125, .125, 129)
    data['acceleration'][:, :, 1] = -.125
    data['cross_compliance'][:, 1] = np.linspace(-.0625, .0625, 129)
    result, _ = run(data)
    assert not np.array_equal(result.position[0], result.position[-1])


def test_kernel_branch_change(run):
    data = _case(np.float32)
    data['position'][0, 1, 0] = 1.03125
    data['inv_mass'][0, 0] = 0
    data['cross_compliance'][:] = .125
    first, _ = run(data)
    assert first.branch[0, 0, 0] == 1 and first.stretch[0, 0, 0] < 1
    data['iterations'] = 2
    second, _ = run(data)
    assert second.branch[0, 0, 0] == -1


def test_invalid_environment(run):
    data = _case(np.float32, 7, 2)
    data['valid'][1] = False
    data['valid'][2, 0] = False
    for name in ('position', 'velocity', 'acceleration', 'inv_mass'):
        data[name][~data['valid']] = np.nan
    data['constraint_valid'][3] = False
    for name in ('direction', 'material', 'tension_compliance', 'compression_compliance', 'cross_compliance'):
        data[name][[1, 3]] = np.nan
    result, _ = run(data)
    assert not result.position[1].any() and not result.branch[3].any()


def test_single_axis(run):
    data = _case(np.float32, 7)
    data['direction_valid'] = np.ones((7, 1, 2), bool)
    data['direction_valid'][::2, :, 1] = False
    data['direction'][::2, :, 1] = np.nan
    data['direction'][1::2, :, 0] = 0
    data['tension_compliance'][::2, :, 1] = np.nan
    data['cross_compliance'].fill(np.nan)
    result, _ = run(data)
    np.testing.assert_array_equal(result.branch[:2, 0], [[1, 0], [0, -1]])


def test_fixed_and_degenerate(run):
    data = _case(np.float32, 64)
    data['inv_mass'][0] = 0
    data['position'][0, 0] = -0.
    data['material'][1] = 0
    data['position'][2, 1] = data['position'][2, 0]
    data['direction'][3, 0, 1] = data['direction'][3, 0, 0]
    for name in ('tension_compliance', 'compression_compliance', 'cross_compliance'):
        data[name][3] = 0
    data['velocity'][0] = .5
    data['position'][4, 1, 0] = 1.
    result, _ = run(data)
    assert not result.branch[[0, 1, 3]].any()
    assert result.branch[4, 0, 0] == 1


def test_prediction_only(run):
    data = _case(np.float32, 7, 2)
    data['iterations'] = 0
    data['velocity'][:, 1] = [.1, .2, -.3]
    data['acceleration'][:, 2] = [-.2, .3, .5]
    result, _ = run(data)
    np.testing.assert_array_equal(result.position, result.predicted_position)
    assert not result.multiplier.any() and not result.branch.any()


@pytest.mark.simulator
def test_nki_public_entry():
    from neuron_sim.pbd.material.pbd_woven_response import kernel as woven

    data = _case(np.float32, 129, 2)
    kernel_check(data, woven.pbd_woven_response(**data))
    data['cross_compliance'].fill(1.)
    with pytest.raises(ValueError, match='semidefinite'):
        woven.prepare(**data)
    empty = _case(np.float32, 7, 0)
    kernel_check(empty, woven.pbd_woven_response(**empty))


@pytest.mark.simulator
def test_nki_detect_missing_cross_response(monkeypatch):
    from neuron_sim.pbd.material.pbd_woven_response import kernel as woven

    data = _case(np.float32, 7, 2)
    data['direction'][:] = [[4, 1], [1, 5]]
    data['cross_compliance'].fill(0.)
    monkeypatch.setattr(woven, '_cross_response', lambda cx, gradients, weights: cx.binary('fill', weights[0], 0.))
    wrong = woven.pbd_woven_response(**data)
    with pytest.raises(AssertionError, match='position'):
        kernel_check(data, wrong)
