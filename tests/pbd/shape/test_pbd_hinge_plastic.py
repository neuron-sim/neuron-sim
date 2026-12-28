"""Independent radial angles, finite differences and plastic hinge replay, then plastic bending frames of the
kernel replayed against the reference at both simulation levels.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_hinge_plastic.reference import pbd_hinge_plastic
from neuron_sim.pbd.shape.pbd_hinge_plastic.reference import pbd_hinge_plastic as reference
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_check(actual, expected, dtype, *, difference=False, scale=None, rounds=1):
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape and actual.dtype == dtype
    unit = 16 * np.finfo(dtype).eps ** (0.8 if difference and dtype == np.float64 else 1)
    bound = unit * rounds * (1 + (abs(expected) if scale is None else scale))
    ratio = abs(actual.astype(float) - expected) / bound
    assert ratio.max() <= 1, ratio.max()


def _case(dtype, angles, shared=False):
    angles = np.atleast_1d(angles)
    position = np.tile(np.array([[0, 0, 0], [2, 0, 0], [.5, 1, 0], [1.25, -1, 0],
                                 [1, .8, -.6]], dtype), (len(angles), 1, 1))
    position[:, 3, 1] = -np.cos(angles)
    position[:, 3, 2] = -np.sin(angles)
    hinges = np.array([[0, 1, 2, 3], [0, 1, 3, 4]])[:2 if shared else 1]
    shape = len(position), len(hinges)
    return dict(timestep=.5, position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.ones(position.shape[:2], dtype),
                rest_angle=np.zeros(shape, dtype), yield_min=np.full(shape, -.375, dtype),
                yield_max=np.full(shape, .25, dtype), compliance=np.full(shape, .125, dtype),
                hinges=hinges, valid=np.ones(position.shape[:2], bool), constraint_valid=np.ones(shape, bool),
                iterations=1, substeps=1, hinge_id=np.arange(len(hinges)))


def _angle(points):
    start, end, left, right = np.moveaxis(points, -2, 0)
    axis = end - start
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    radial = left - start
    radial -= np.sum(radial * axis, axis=-1, keepdims=True) * axis
    opposite = start - right
    return np.arctan2(np.sum(np.cross(axis, radial) * opposite, axis=-1), np.sum(radial * opposite, axis=-1))


def _gradient(points):
    step = np.finfo(float).eps ** .2
    offsets = np.array([-2, -1, 1, 2])[:, None, None, None] * np.eye(12).reshape(12, 4, 3) * step
    samples = _angle(points[..., None, None, :, :] + offsets)
    values = np.unwrap(samples, axis=-2)
    derivative = np.einsum('...ij,i->...j', values, [1, -8, 8, -1]) / (12 * step)
    return derivative.reshape(points.shape)


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('limits', [(-.375, .25), (-10., 10.)])
def test_continuous_reversal(dtype, sign, limits):
    previous = reference = 0.
    history = None
    for sample in (1., 2.8, 3.3, 4.9, 6.4, 8., 9.6, 9.5, 9.2, 7., 4.5, 2., -.5, -3., -3.4):
        case = _case(dtype, sign * sample)
        case['iterations'] = 0
        case['yield_min'][:] = limits[0]
        case['yield_max'][:] = limits[1]
        principal = _angle(case['position'][0, :4].astype(float))
        previous += np.angle(np.exp(1j * (principal - previous)))
        trial = previous - reference
        increment = trial - min(max(trial, limits[0]), limits[1])
        reference += increment
        result = pbd_hinge_plastic(**case, history=history)
        history = result.history
        _reference_check(history.angle, [[previous]], dtype)
        _reference_check(history.rest_angle, [[reference]], dtype)
        _reference_check(result.plastic_increment, [[increment]], dtype)
        np.testing.assert_array_equal(result.position, case['position'])
        np.testing.assert_array_equal(result.multiplier, 0)


@pytest.mark.parametrize('compliance', [0., .125])
def test_tip_unloading(dtype, compliance):
    case = _case(dtype, [1., -1.])
    case['inv_mass'][:, :3] = 0
    case['compliance'][:] = compliance
    first = pbd_hinge_plastic(**case)
    rest = np.array([.75, -.625])
    _reference_check(first.history.rest_angle[:, 0], rest, dtype)
    for result, angles in [(first, np.array([1., -1.])),
                           (pbd_hinge_plastic(**(case | {'position': _case(dtype, [.6, -.5])['position']}),
                                              history=first.history), np.array([.6, -.5]))]:
        change = (rest - angles) / (1 + compliance / .25)
        _reference_check(result.multiplier[:, 0], change, dtype)
        _reference_check(result.history.angle[:, 0], angles + np.arctan(change), dtype)
        _reference_check(result.history.rest_angle[:, 0], rest, dtype)
        np.testing.assert_array_equal(result.position[:, :3], case['position'][:, :3])
        np.testing.assert_array_equal(result.velocity[:, :3], 0)


def test_projection_across_seam(dtype):
    case = _case(dtype, [3., -3.])
    case['yield_min'][:] = -5
    case['yield_max'][:] = 5
    case['inv_mass'][:, :3] = 0
    case['iterations'] = 0
    history = pbd_hinge_plastic(**case).history
    case['position'][:] = _case(dtype, [3.4, -3.4])['position']
    case['iterations'] = 1
    result = pbd_hinge_plastic(**case, history=history)
    change = np.array([-3.4, 3.4]) / 1.5
    _reference_check(result.multiplier[:, 0], change, dtype)
    _reference_check(result.history.angle[:, 0], np.array([3.4, -3.4]) + np.arctan(change), dtype)
    np.testing.assert_array_equal(result.history.rest_angle, 0)


def test_repeated_substep_yield(dtype):
    case = _case(dtype, [0., 0.])
    case['inv_mass'][:, :3] = 0
    case['velocity'][:, 3, 2] = [-2., 2.]
    case.update(iterations=4, substeps=2)
    result = pbd_hinge_plastic(**case)
    _replay(case, result, dtype)
    assert result.plastic_increment[0, 0] > 0 > result.plastic_increment[1, 0]


def test_half_turn(dtype):
    case = _case(dtype, 0.)
    case['position'][0, 3, 1] = 1
    case['iterations'] = 0
    result = pbd_hinge_plastic(**case)
    _reference_check(result.history.angle, [[-np.pi]], dtype)
    _reference_check(result.history.rest_angle, [[-np.pi + .375]], dtype)


def _replay(case, result, dtype, rows=slice(None)):
    position = case['position'].astype(float)
    velocity = case['velocity'].astype(float)
    mass = case['inv_mass'].astype(float)
    hinges = case['hinges']
    weights = mass[:, hinges]
    step = case['timestep'] / case['substeps']
    alpha = case['compliance'].astype(float) / step**2
    target = case['rest_angle'].astype(float)
    angle = target.copy()
    for _ in range(case['substeps']):
        start = position
        predicted = start + step * (velocity + step * case['acceleration'].astype(float)) * (mass > 0)[..., None]
        position = predicted.copy()
        multiplier = np.zeros_like(target)
        for sweep in range(case['iterations'] + 1):
            points = position[:, hinges]
            angle += np.angle(np.exp(1j * (_angle(points) - angle)))
            if sweep == 0:
                old = target
                target = np.maximum(angle - case['yield_max'], np.minimum(old, angle - case['yield_min']))
                increment = target - old
            if sweep == case['iterations']:
                break
            gradient = _gradient(points)
            response = np.einsum('ehi,ehij,ehij->eh', weights, gradient, gradient)
            # A hinge's change is scaled by the reciprocal of the largest solved-hinge count among its nodes, for the
            # multiplier and the motion alike: the plain sum over-shoots a node with several hinges, which diverges
            # on a mesh, and scaling only the motion would soften a compliant hinge.
            counts = np.zeros(position.shape[:2])
            for slot, indices in enumerate(hinges):
                counts[:, indices] += (response[:, slot] > 0)[:, None]
            delta = (target - angle - alpha * multiplier) / (response + alpha)
            delta /= np.maximum(counts[:, hinges].max(axis=-1), 1)
            multiplier += delta
            moves = np.zeros_like(position)
            for slot, indices in enumerate(hinges):
                for corner, node in enumerate(indices):
                    moves[:, node] += (mass[:, node] * delta[:, slot])[:, None] * gradient[:, slot, corner]
            position += moves
        velocity = (position - start) / step
    for actual, expected in [(result.predicted_position, predicted), (result.position, position),
                             (result.multiplier, multiplier), (result.history.angle, angle),
                             (result.history.rest_angle, target), (result.plastic_increment, increment)]:
        _reference_check(actual[rows], expected, dtype, difference=True)
    _reference_check(result.velocity[rows], velocity, dtype, difference=True,
                     scale=(abs(position) + abs(start)) / step, rounds=case['iterations'] * case['substeps'])


@pytest.mark.parametrize(('iterations', 'substeps'), [(1, 1), (4, 1), (3, 3)])
def test_rotated_shared_replay(dtype, iterations, substeps):
    case = _case(dtype, np.linspace(-.9, 1.1, 7), shared=True)
    rng = np.random.default_rng(54)
    rotation, _ = np.linalg.qr(rng.normal(size=(7, 3, 3)))
    case['position'][:] = case['position'] @ rotation + rng.uniform(-.2, .2, (7, 1, 3))
    case['velocity'][:] = rng.normal(0, .05, case['velocity'].shape)
    case['acceleration'][:] = rng.normal(0, .1, case['velocity'].shape)
    case['inv_mass'][:] = [.5, 2, 1, .75, 0]
    case['compliance'][:, 1] = .03125
    case.update(iterations=iterations, substeps=substeps)
    result = pbd_hinge_plastic(**case)
    _replay(case, result, dtype)
    np.testing.assert_array_equal(result.position[:, 4], case['position'][:, 4])
    np.testing.assert_array_equal(result.velocity[:, 4], 0)


def test_mixed_batch(dtype):
    angles = np.linspace(-1.5, 1.5, 129)
    case = _case(dtype, angles)
    case['iterations'] = 3
    position = case['position']
    position[0, 1] = position[0, 0]
    position[7, 2] = [1, 0, 0]
    position[63, 3] = position[63, 1]
    case['inv_mass'][64] = 0
    case['constraint_valid'][99] = False
    case['compliance'][99] = np.nan
    case['valid'][127, 3] = False
    position[127, 3] = np.nan
    bad = [0, 7, 63, 64, 99, 127]
    good = np.ones(129, bool)
    good[bad] = False
    with np.errstate(all='raise'):
        result = pbd_hinge_plastic(**case)
    np.testing.assert_array_equal(result.responsive[:, 0], good)
    expected = np.where(case['valid'][..., None], position, 0)
    assert result.position[bad].tobytes() == expected[bad].tobytes()
    for field in (result.velocity, result.multiplier, result.plastic_increment,
                  result.history.rest_angle, result.history.angle):
        assert field[bad].tobytes() == np.zeros_like(field[bad]).tobytes()
    clean = _case(dtype, angles[good])
    clean['iterations'] = 3
    _replay(clean, result, dtype, good)


def test_history_lifetime(dtype):
    case = _case(dtype, [1.] * 5)
    case['hinge_id'] = np.zeros((5, 1), int)
    history = pbd_hinge_plastic(**case).history
    case['hinge_id'][1] = 9
    case['position'][:] = _case(dtype, .6)['position']
    case['inv_mass'][3] = 0
    case['constraint_valid'][4] = False
    case['rest_angle'][4] = np.nan
    result = pbd_hinge_plastic(**case, history=history, reset=np.arange(5) == 2)
    _reference_check(result.history.rest_angle[:4, 0], [.75, .35, .35, .75], dtype)
    np.testing.assert_array_equal(result.history.active[:, 0], [True, True, True, True, False])
    np.testing.assert_array_equal(result.history.angle[3], history.angle[3])
    _reference_check(history.rest_angle[:, 0], [.75] * 5, dtype)
    case['constraint_valid'][:] = True
    case['rest_angle'][:] = 0
    restored = pbd_hinge_plastic(**case, history=result.history)
    _reference_check(restored.history.rest_angle[4], [.35], dtype)
    case['hinges'][0] = [1, 0, 2, 3]
    changed = pbd_hinge_plastic(**case, history=history)
    _reference_check(changed.history.rest_angle[:, 0], [-.225, -.225, -.225, 0, -.225], dtype)


def test_empty(dtype):
    case = _case(dtype, 0.)
    for name in ('hinges', 'hinge_id'):
        case[name] = case[name][:0]
    for name in ('constraint_valid', 'compliance', 'yield_min', 'yield_max', 'rest_angle'):
        case[name] = case[name][:, :0]
    case['acceleration'][:] = 2
    result = pbd_hinge_plastic(**case)
    predicted = case['position'] + .5
    assert result.velocity.tobytes() == ((predicted - case['position']) / .5).tobytes()
    assert result.position.tobytes() == predicted.tobytes()
    assert result.multiplier.shape == (1, 0)


def _frame(angles, *, iterations=2, substeps=1, shared=False):
    angles = np.atleast_1d(angles)
    position = np.tile(np.array([[0, 0, 0], [2, 0, 0], [.4, 1, 0], [1.2, 0, 0], [1, .8, -.6]], np.float32),
                       (len(angles), 1, 1))
    position[:, 3, 1] = -np.cos(angles)
    position[:, 3, 2] = -np.sin(angles)
    hinges = np.array([[0, 1, 2, 3], [0, 1, 3, 4]])[:2 if shared else 1]
    shape = len(angles), len(hinges)
    return dict(timestep=.5, position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                inv_mass=np.ones(position.shape[:2], np.float32), rest_angle=np.zeros(shape, np.float32),
                yield_min=np.full(shape, -.375, np.float32), yield_max=np.full(shape, .25, np.float32),
                compliance=np.full(shape, .125, np.float32), hinges=hinges, valid=np.ones(position.shape[:2], bool),
                constraint_valid=np.ones(shape, bool), iterations=iterations, substeps=substeps,
                hinge_id=np.arange(len(hinges), dtype=np.int64) + 2**55)


def _kernel_check(case, actual, expected):
    for name in ('responsive', 'history.active', 'history.hinge_id', 'history.hinges'):
        left, right = (actual.history, expected.history) if '.' in name else (actual, expected)
        key = name.split('.')[-1]
        np.testing.assert_array_equal(getattr(left, key), getattr(right, key), strict=True)
    fixed = ~case['valid'] | (case['inv_mass'] == 0)
    inactive = ~expected.responsive
    ratios = {}
    for name in ('position', 'predicted_position', 'velocity', 'multiplier', 'plastic_increment',
                 'angle', 'rest_angle'):
        history = name in ('angle', 'rest_angle')
        value = getattr(actual.history if history else actual, name)
        target = getattr(expected.history if history else expected, name)
        assert value.dtype == target.dtype == np.float32 and value.shape == target.shape
        exact = fixed | inactive.all(axis=1)[:, None] if value.ndim == 3 else inactive
        np.testing.assert_array_equal(value[exact].view(np.uint32), target[exact].view(np.uint32), err_msg=name)
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        truth = target[finite].astype(float)
        ratio = abs(value[finite] - truth) / (16 * np.finfo(np.float32).eps * (1 + abs(truth)))
        ratios[name] = float(ratio.max(initial=0))
        assert ratios[name] <= 1, ratios


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def replay(request, tmp_path, monkeypatch):
    from neuron_sim.pbd.shape.pbd_hinge_plastic import kernel as device
    from neuron_sim.runtime.conv import CAPACITY

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    if request.param == 'trn2':
        tools = compiled.namespace()

    def run(*frames, history=None):
        first = frames[0]
        kernel = device.build((first['position'].shape[1], first['hinges'], first['iterations'], first['substeps']))
        assert 0 < kernel.sbuf_peak <= CAPACITY
        calls = 0

        def launch(*args):
            nonlocal calls
            calls += 1
            if request.param == 'nki':
                tiles = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / str(calls)
                folder.mkdir()
                neff, tiles = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                    simulate_compiled=True)
                assert neff and Path(neff).stat().st_size > 0
                counts = tools['instruction_counts'](folder)
                assert counts['TENSOR_TENSOR'] > 0
            for mask in tiles[5:7]:
                assert mask.dtype == np.int32
                assert ((mask == 0) | (mask == 1)).all()
            return tiles

        actual_history = expected_history = history
        results = []
        for frame in frames:
            expected = reference(**frame, history=expected_history)
            actual = device.pbd_hinge_plastic(**frame, history=actual_history, kernel=kernel, launch=launch)
            _kernel_check(frame, actual, expected)
            actual_history, expected_history = actual.history, expected.history
            results.append(actual)
        assert calls == sum((len(frame['position']) + 127) // 128 for frame in frames)
        return results

    return run


def test_turns_and_unloading(replay):
    frames = [_frame([angle, -angle], iterations=0) for angle in (2.8, 3.4, 6., 8.5, 7.7, 5.)]
    results = replay(*frames)
    assert results[3].history.angle[0, 0] > 2 * np.pi
    assert results[-1].plastic_increment[0, 0] < 0 < results[-1].plastic_increment[1, 0]


def test_half_turn_and_initial_branch(replay):
    case = _frame([0., .8, -.8, 0., 0.], iterations=0)
    case['position'][0, 3, 1:] = [1, 0]
    case['rest_angle'][1:, 0] = [19, -19, 19 * np.pi, -19 * np.pi]
    result, = replay(case)
    assert result.history.angle[0, 0] == -np.float32(np.pi)


def test_projection_crosses_seam(replay):
    frames = [_frame([angle, -angle]) for angle in (3., 3.4)]
    for frame in frames:
        frame['inv_mass'][:, :3] = 0
    frames[1]['yield_min'][:] = -5
    frames[1]['yield_max'][:] = 5
    frames[1]['compliance'][:] = 0
    results = replay(*frames)
    assert results[-1].multiplier[0, 0] < 0 < results[-1].multiplier[1, 0]


def test_shared_jacobi(replay):
    case = _frame(np.linspace(-1.3, 1.4, 7), shared=True, iterations=3)
    case['inv_mass'][:] = [1.5, .75, .5, 1.25, 2]
    case['velocity'][:, 1, 1] = .125
    case['acceleration'][:, 2, 2] = -.25
    case['position'][:] = case['position'][..., [2, 0, 1]]
    result, = replay(case)
    assert (result.multiplier != 0).all()


def test_substep_diagnostics(replay):
    case = _frame([0., 0.], substeps=2)
    case['inv_mass'][:, :3] = 0
    case['velocity'][:, 3, 2] = [-2., 2.]
    result, = replay(case)
    assert result.plastic_increment[0, 0] > 0 > result.plastic_increment[1, 0]


def test_frozen_and_revoked(replay):
    case = _frame(np.linspace(.5, .9, 7))
    history = reference(**case).history
    case['position'][0, 1] = 0
    case['position'][1, 2, 1] = 0
    case['position'][2, 3, 1:] = 0
    case['inv_mass'][3] = 0
    case['valid'][4, 0] = False
    case['constraint_valid'][5] = False
    case['rest_angle'][5] = np.nan
    case['compliance'][5] = np.inf
    case['velocity'][3] = np.nan
    result, = replay(case, history=history)
    assert not result.responsive[:6].any() and result.responsive[6].all()


def test_identity_and_consecutive_resets(replay):
    frames = [_frame([angle, -angle, angle, -angle], iterations=1) for angle in (2.8, 3.5, 3.7, 3.9)]
    for index, frame in enumerate(frames[1:]):
        frame['reset'] = np.array([True, False, False, False])
        frame['hinge_id'] = np.broadcast_to(frame['hinge_id'], (4, 1)).copy()
        frame['hinge_id'][1] += index + 1
        frame['constraint_valid'][2] = index != 0
    result = replay(*frames)[-1]
    assert result.history.angle[0, 0] < 0 < result.history.angle[1, 0]
    assert result.history.angle[3, 0] < -np.pi


def test_endpoint_change(replay):
    case = _frame(1.2)
    history = reference(**case).history
    case['hinges'][0] = [1, 0, 2, 3]
    result, = replay(case, history=history)
    assert result.history.angle.item() < 0


def test_tail_and_dynamic_inputs(replay):
    frames = [_frame(np.linspace(-2., 2., 129) + offset, shared=True) for offset in (0., .3)]
    for index, frame in enumerate(frames):
        frame['constraint_valid'][index::5, 1] = False
        frame['inv_mass'][1::3, 0] = 0
        frame['compliance'][:, 0] = np.linspace(.05, .3, 129)
        frame['acceleration'][:, 4, 1] = -.1 * index
        frame['timestep'] = .5 + .25 * index
    result = replay(*frames)[-1]
    assert not np.array_equal(result.position[0], result.position[-1])
