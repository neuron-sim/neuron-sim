"""Dense hinge forms from altitude projections, independent of cotangent evaluation, then identical resident
hinge graphs exercised through both CPU execution levels of the kernel.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_isometric_bend.reference import _bend_energy_gradients, _bend_stencil, pbd_isometric_bend
from neuron_sim.pbd.shape.pbd_isometric_bend.reference import pbd_isometric_bend as reference


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected, magnitude=None, rounds=1):
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape
    scale = abs(expected) if magnitude is None else magnitude
    bound = 16 * np.finfo(actual.dtype).eps * rounds * (1 + scale)
    ratio = np.max(abs(actual.astype(float) - expected) / bound, initial=0)
    assert ratio <= 1, ratio


def _exact(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def _dense(reference):
    start, end, left, right = reference.astype(float)
    axis = end - start
    length = np.linalg.norm(axis)
    row = np.zeros(4)
    area = 0.0
    for index, tip in enumerate((left, right), 2):
        fraction = (tip - start) @ axis / length**2
        height = np.linalg.norm(tip - (start + fraction * axis))
        area += length * height / 2
        row[index] = length / height
        row[:2] -= row[index] * np.array([1 - fraction, fraction])
    return 3 * np.outer(row, row) / area


def _energy(matrix, points):
    return np.trace(points.T @ matrix @ points) / 2


def _rank_one_energy(matrix, gradient):
    """Avoid cancellation near flat states using Q = Q[:,i] Q[i,:] / Q[i,i]."""
    pivot = np.argmax(matrix.diagonal())
    return (gradient[pivot] @ gradient[pivot]) / (2 * matrix[pivot, pivot])


@pytest.mark.parametrize('tip', [[1, -1, 0], [2.5, -2, 0], [0.5, -1.5, 2], [-1, 0, 1]])
def test_dense_and_differences(dtype, tip):
    reference = np.array([[0, 0, 0], [2, 0, 0], [-0.5, 1, 0], tip], dtype)
    points = reference.copy()
    points[2] += [0.25, -0.125, 0.5]
    matrix = _dense(reference)
    stencil, scale = _bend_stencil(reference)
    energy, gradients = _bend_energy_gradients(points, stencil, scale)
    assert energy.dtype == gradients.dtype == stencil.dtype == scale.dtype == dtype
    coords = points.astype(float)
    _reference_check(energy, _energy(matrix, coords))
    _reference_check(gradients, matrix @ coords)
    numeric = np.empty_like(coords)
    for index in np.ndindex(coords.shape):
        offset = np.zeros_like(coords)
        offset[index] = 0.5
        numeric[index] = _energy(matrix, coords + offset) - _energy(matrix, coords - offset)
    _reference_check(gradients, numeric)
    rest, _ = _bend_energy_gradients(reference, stencil, scale)
    _reference_check(rest, _energy(matrix, reference.astype(float)))


def _case(dtype, count=1):
    reference = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [1.5, -1.5, 2], [-1, 0.25, 0]], dtype)
    rest = np.tile(reference, (count, 1, 1))
    rest[1::2, 3, 2] = 0
    position = rest.copy()
    position[:, 3, 2] += 0.5
    position[:, 4, 2] -= 0.375
    rng = np.random.default_rng(71)
    return dict(timestep=0.25, position=position, rest_position=rest,
                velocity=rng.uniform(-0.25, 0.25, position.shape).astype(dtype),
                acceleration=rng.uniform(-0.5, 0.5, position.shape).astype(dtype),
                inv_mass=np.tile(np.array([0, 1, 0.5, 2, 1], dtype), (count, 1)),
                hinges=np.array([[0, 1, 2, 3], [0, 2, 1, 4]]), valid=np.ones((count, 5), bool),
                compliance=np.tile(np.array([0.125, 0.25], dtype), (count, 1)),
                constraint_valid=np.ones((count, 2), bool), iterations=4)


def _replay(case):
    step = case['timestep']
    original, velocity, acceleration, weights, rest, alpha = (
        case[key].astype(float) for key in ('position', 'velocity', 'acceleration', 'inv_mass',
                                            'rest_position', 'compliance'))
    alpha /= step**2
    dynamic = weights > 0
    predicted = original.copy()
    predicted[dynamic] += step * (velocity[dynamic] + step * acceleration[dynamic])
    projected = predicted.copy()
    multiplier = np.zeros_like(alpha)
    target = np.zeros_like(alpha)
    for env, points in enumerate(projected):
        matrices = [_dense(rest[env, nodes]) for nodes in case['hinges']]
        for slot, nodes in enumerate(case['hinges']):
            target[env, slot] = _rank_one_energy(matrices[slot], matrices[slot] @ rest[env, nodes])
        for _ in range(case['iterations']):
            # A hinge's change is scaled by the reciprocal of the largest solved-hinge count among its nodes, for the
            # multiplier and the motion alike: the plain sum over-shoots a node with several hinges, which diverges
            # on a mesh, and scaling the motion alone would soften a compliant hinge.
            change = np.zeros_like(points)
            counts = np.zeros(len(points))
            rows = []
            for slot, nodes in enumerate(case['hinges']):
                matrix = matrices[slot]
                gradient = matrix @ points[nodes]
                residual = _rank_one_energy(matrix, gradient) - target[env, slot]
                response = sum(weights[env, node] * (row @ row) for node, row in zip(nodes, gradient, strict=True))
                counts[nodes] += response > 0
                rows.append((slot, nodes, gradient, residual, response))
            for slot, nodes, gradient, residual, response in rows:
                soft = alpha[env, slot]
                delta = -(residual + soft * multiplier[env, slot]) / (response + soft) / max(counts[nodes].max(), 1)
                multiplier[env, slot] += delta
                for node, row in zip(nodes, gradient, strict=True):
                    change[node] += weights[env, node] * delta * row
            points += change
    return predicted, projected, (projected - original) / step, multiplier, target


@pytest.mark.parametrize('count, rounds', [(1, 0), (7, 1), (129, 4)])
@pytest.mark.parametrize('rigid', [False, True])
def test_shared_hinges(dtype, count, rounds, rigid):
    case = _case(dtype, count)
    case['iterations'] = rounds
    if rigid:
        case['compliance'].fill(0)
    expected = _replay(case)
    result = pbd_isometric_bend(**case)
    assert all(field.dtype == dtype for field in result)
    _reference_check(result.predicted_position, expected[0])
    _reference_check(result.position, expected[1])
    magnitude = (abs(expected[1]) + abs(case['position'].astype(float))) / case['timestep']
    _reference_check(result.velocity, expected[2], magnitude, max(1, rounds))
    _reference_check(result.multiplier, expected[3])
    _reference_check(result.rest_energy, expected[4])
    _exact(result.position[:, 0], case['position'][:, 0])
    _exact(result.velocity[:, 0], np.zeros((count, 3), dtype))


@pytest.mark.parametrize('order', [[1, 0, 3, 2], [1, 0, 2, 3], [0, 1, 3, 2]])
def test_hinge_order(dtype, order):
    case = _case(dtype, 7)
    expected = _replay(case)
    case['hinges'] = case['hinges'][:, order]
    result = pbd_isometric_bend(**case)
    _reference_check(result.position, expected[1])
    _reference_check(result.multiplier, expected[3])
    _reference_check(result.rest_energy, expected[4])


def test_rigid_motion(dtype):
    case = _case(dtype, 7)
    expected = _replay(case)
    rotation = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype)
    shift = np.array([0.5, -0.25, 1], dtype)
    for name in ('position', 'rest_position', 'velocity', 'acceleration'):
        case[name] = case[name] @ rotation
    case['position'] += shift
    result = pbd_isometric_bend(**case)
    _reference_check(result.position, expected[1] @ rotation + shift)
    _reference_check(result.multiplier, expected[3])
    _reference_check(result.rest_energy, expected[4])
    _reference_check(result.velocity, expected[2] @ rotation,
                     (abs(expected[1] @ rotation + shift) + abs(case['position'].astype(float))) / case['timestep'], 4)


def test_folded_rest(dtype):
    case = _case(dtype, 2)
    case['position'] = case['rest_position'].copy()
    case['velocity'].fill(0)
    case['acceleration'].fill(0)
    result = pbd_isometric_bend(**case)
    assert result.rest_energy[0, 0] > 0
    _exact(result.position, case['position'])
    _exact(result.velocity, case['velocity'])
    _exact(result.multiplier, np.zeros_like(case['compliance']))


def test_collapsed_current_face(dtype):
    case = _case(dtype)
    case['velocity'].fill(0)
    case['acceleration'].fill(0)
    case['position'][0, 2] = [0, 0, 0]
    case['position'][0, 3] = [1.5, 0, 0.5]
    case['inv_mass'][0] = [1, 0, 0, 0, 0]
    case['iterations'] = 1
    case['constraint_valid'][0, 1] = False
    matrix = _dense(case['rest_position'][0, :4])
    points = case['position'][0, :4].astype(float)
    gradient = (matrix @ points)[0]
    deficit = _energy(matrix, case['rest_position'][0, :4].astype(float)) - _energy(matrix, points)
    delta = deficit / (gradient @ gradient + 2)
    assert delta > 0
    result = pbd_isometric_bend(**case)
    _reference_check(result.multiplier, [[delta, 0]])
    _reference_check(result.position[0, 0], points[0] + delta * gradient)
    _exact(result.position[:, 1:], case['position'][:, 1:])


def test_no_response(dtype):
    case = _case(dtype, 7)
    case['constraint_valid'][:, 1] = False
    case['rest_position'][0, 2] = [1, 0, 0]
    case['rest_position'][1, 3] = [1, 0, 0]
    case['rest_position'][2, 1] = 0
    case['inv_mass'][3] = 0
    case['rest_position'][3, 3, 2] = 2
    case['constraint_valid'][4, 0] = False
    case['valid'][5, 3] = False
    case['rest_position'][4:6, 3] = np.nan
    case['compliance'][4:6] = np.nan
    case['position'][6] = 1
    case['velocity'][6] = case['acceleration'][6] = 0
    original = case['position']
    dynamic = case['valid'] & (case['inv_mass'] > 0)
    predicted = np.where(case['valid'][..., None], original, 0)
    predicted[dynamic] += 0.25 * (case['velocity'][dynamic] + 0.25 * case['acceleration'][dynamic])
    with np.errstate(all='raise'):
        result = pbd_isometric_bend(**case)
    _exact(result.position, predicted)
    _exact(result.velocity, np.where(dynamic[..., None], (predicted - original) * 4, 0))
    _exact(result.multiplier, np.zeros_like(case['compliance']))
    _exact(result.rest_energy[[0, 1, 2, 4, 5]], np.zeros((5, 2), dtype))
    assert np.all(result.rest_energy[[3, 6], 0] > 0)


def test_empty(dtype):
    case = _case(dtype)
    case['hinges'] = case['hinges'][:0]
    for key in ('compliance', 'constraint_valid'):
        case[key] = case[key][:, :0]
    result = pbd_isometric_bend(**case)
    _exact(result.position, result.predicted_position)
    assert result.rest_energy.shape == result.multiplier.shape == (1, 0)


@pytest.mark.parametrize('key, value', [('iterations', -1), ('iterations', True), ('timestep', 0),
                                        ('hinges', np.array([[0, 1, 2, 5], [0, 2, 1, 4]])),
                                        ('compliance', np.array([[-1., 0.]])),
                                        ('rest_position', np.full((1, 5, 3), np.nan))])
def test_invalid(key, value):
    case = _case(np.float64)
    case[key] = value
    with pytest.raises(ValueError):
        pbd_isometric_bend(**case)


def _kernel_check(case, actual):
    expected = reference(**case)
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        assert np.isfinite(got).all()
        scale = abs(want.astype(float))
        rounds = 1
        if name == 'velocity':
            initial = np.where(case['valid'][..., None], case['position'], 0.)
            scale = (abs(expected.position.astype(float)) + abs(initial.astype(float))) / case['timestep']
            rounds = max(1, case['iterations'])
        error = abs(got.astype(float) - want)
        ratio = error / (16 * np.finfo(np.float32).eps * rounds * (scale + 1))
        assert ratio.max(initial=0) <= 1, name
    static = ~case['valid'] | (case['inv_mass'] == 0)
    for got, want in zip(actual[:3], expected[:3], strict=True):
        assert got[static].tobytes() == want[static].tobytes()
    silent = expected.multiplier == 0
    assert actual.multiplier[silent].tobytes() == expected.multiplier[silent].tobytes()
    empty = expected.rest_energy == 0
    assert actual.rest_energy[empty].tobytes() == expected.rest_energy[empty].tobytes()
    unchanged = silent.all(axis=1)
    for got, want in zip(actual[:3], expected[:3], strict=True):
        assert got[unchanged].tobytes() == want[unchanged].tobytes()


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, monkeypatch, tmp_path):
    from neuron_sim.pbd.shape.pbd_isometric_bend import kernel as bend

    compiled = request.param == 'trn2'
    if compiled:
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        from tests.support.compiled import compile_trn2

    def execute(case, kernel=None, frame=0):
        model, data = bend.prepare(**case)
        if kernel is None:
            kernel = bend.build(model)
        assert kernel.sbuf_peak <= 212984
        batches = []
        for index, args in enumerate(kernel.batches(data)):
            if compiled:
                folder = tmp_path / f'{frame}-{index}'
                folder.mkdir()
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            else:
                outputs = kernel.simulate_batch(*args)
            assert len(outputs) == 5 and all(array.shape[:2] == (128, 1) for array in outputs)
            batches.append(outputs)
        assert len(batches) == (data.nenv + 127) // 128
        arrays = [np.concatenate(parts)[:data.nenv, 0] for parts in zip(*batches, strict=True)]
        actual = bend.IsometricBendStep(*arrays[:3], *(array[:, :len(model.hinges), 0] for array in arrays[3:]))
        _kernel_check(case, actual)
        return actual, kernel

    return execute


@pytest.mark.parametrize('count,rounds', [(1, 1), (7, 0), (129, 4)])
def test_shared_nodes(run, count, rounds):
    case = _case(np.float32, count)
    case['iterations'] = rounds
    case['position'][:, 0, 0] = -0.
    case['compliance'][1::3] = 0
    case['inv_mass'][2::3, 0] = 1.5
    result, _ = run(case)
    assert result.rest_energy[0, 0] > 0
    if rounds:
        assert np.all(result.multiplier[0] != 0)


def test_same_edge_reverse_order(run):
    case = _case(np.float32, 7)
    case['hinges'][1] = [1, 0, 4, 2]
    case['inv_mass'][:, 0] = .75
    case['iterations'] = 2
    run(case)


def test_irregular_reference(run):
    case = _case(np.float32, 37)
    rest = case['rest_position']
    rest += np.random.default_rng(93).uniform(-.1, .1, rest.shape).astype(np.float32)
    case['timestep'] = .19
    run(case)


def test_degenerate_and_fixed(run):
    case = _case(np.float32, 7)
    case['constraint_valid'][:, 1] = False
    case['rest_position'][0, 2] = [1, 0, 0]
    case['rest_position'][1, 3] = [1, 0, 0]
    case['rest_position'][2, 1] = 0
    case['inv_mass'][3] = 0
    case['position'][4] = 0
    case['position'][5] = case['rest_position'][5]
    case['position'][6, 2] = 0
    case['velocity'].fill(0)
    case['acceleration'].fill(0)
    result, _ = run(case)
    assert not result.multiplier[:6].any() and result.multiplier[6, 0] != 0


def test_padded_nodes(run):
    case = _case(np.float32, 7)
    case['valid'][::2, 3] = False
    case['constraint_valid'][1::2, 1] = False
    for name in ('position', 'velocity', 'acceleration', 'inv_mass', 'rest_position'):
        case[name][~case['valid']] = np.nan
    case['compliance'][~case['constraint_valid']] = np.nan
    run(case)


def test_empty_topology(run):
    case = _case(np.float32, 7)
    case['hinges'] = case['hinges'][:0]
    for name in ('constraint_valid', 'compliance'):
        case[name] = case[name][:, :0]
    run(case)


def test_reuse_with_reversed_fold(run):
    case = _case(np.float32, 7)
    case['iterations'] = 3
    first, kernel = run(case)
    case['compliance'][:, 0] *= 8
    case['compliance'][:, 1] = 0
    case['inv_mass'][:, 1] = 0
    case['position'][:, 3:, 2] *= -1
    case['valid'][1::2, 4] = False
    case['constraint_valid'][::3, 0] = False
    second, reused = run(case, kernel, 1)
    assert kernel is reused and not np.array_equal(first.multiplier, second.multiplier)
    assert first.position[2, 3, 2] * second.position[2, 3, 2] < 0


@pytest.mark.simulator
def test_nki_fourth_address_fault(monkeypatch):
    from neuron_sim.pbd.shape.pbd_isometric_bend import kernel as bend

    case = _case(np.float32, 7)
    gather = bend.conv.gather_static

    def wrong_endpoint(cx, source, indices):
        if source is cx.fields['position'] and np.array_equal(indices, case['hinges'][:, 3]):
            indices = case['hinges'][:, 2]
        return gather(cx, source, indices)

    monkeypatch.setattr(bend.conv, 'gather_static', wrong_endpoint)
    with pytest.raises(AssertionError, match='position'):
        _kernel_check(case, bend.pbd_isometric_bend(**case))


@pytest.mark.simulator
def test_nki_large_batch():
    from neuron_sim.pbd.shape.pbd_isometric_bend import kernel as bend

    case = _case(np.float32, 2048)
    _kernel_check(case, bend.pbd_isometric_bend(**case))
