"""Complex-step material derivatives and independent Cartesian projection replay, then exercise the seven
frame-alignment outputs on NKI and compiled trn2 programs.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_frame_alignment.reference import FrameAlignment, pbd_frame_alignment
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_check(actual, expected, scale=None, rounds=1):
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape
    magnitude = np.abs(expected) if scale is None else scale
    bound = 16 * np.finfo(actual.dtype).eps * rounds * (1 + magnitude)
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound, initial=0)
    assert ratio <= 1, ratio
    return ratio


def _reference_exact(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def _reference_case(dtype, count=1, groups=1):
    points = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [1, 1, 1], [2, 2, 0]], dtype)
    position = np.tile(points, (count, 1, 1))
    nodes = np.array([[0, 1, 2, 3], [1, 4, 0, 3]])[:groups]
    weights = np.array([[.75, 0, 0, .25], [.125, .75, 0, .125], [0, .25, .5, .25]], dtype)
    target = np.array([[[1, 0, 0], [0, 1, 0]], [[0, 1, 0], [-1, 0, 0]]], dtype)[:groups]
    return dict(timestep=dtype(.5), position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.tile(np.array([1, 2, .5, 1, 1], dtype), (count, 1)),
                nodes=nodes, weights=np.tile(weights, (count, groups, 1, 1)),
                target_frame=np.tile(target, (count, 1, 1, 1)), locked=np.ones((count, groups, 2), bool),
                valid=np.ones(position.shape[:2], bool), constraint_valid=np.ones((count, groups), bool), iterations=1)


def _basis(points, weights):
    origin, end, side = np.moveaxis(weights @ points, -2, 0)
    first = end - origin
    first /= np.sqrt(np.sum(first**2, axis=-1, keepdims=True))
    second = side - origin
    second -= np.sum(first * second, axis=-1, keepdims=True) * first
    second /= np.sqrt(np.sum(second**2, axis=-1, keepdims=True))
    return np.stack((first, second, np.cross(first, second)), axis=-2)


def _differentiate(points, weights):
    step = 1e-25
    offsets = np.eye(points.size).reshape(-1, *points.shape)
    perturbed = _basis(points + 1j * step * offsets, weights)
    return (perturbed[:, :2].imag / step).transpose(1, 2, 0).reshape(2, 3, *points.shape)


@pytest.mark.parametrize('locks', [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize('iterations', [0, 2])
def test_axis_derivatives(dtype, locks, iterations):
    case = _reference_case(dtype)
    case['iterations'] = iterations
    case['locked'][:] = locks
    case['position'][0, 2] += [.25, -.25, .5]
    result = pbd_frame_alignment(**case)
    points = result.position[0, case['nodes'][0]].astype(float)
    weights = case['weights'][0, 0].astype(float)
    frame = _basis(points, weights)
    _reference_check(result.frame[0, 0], frame)
    _reference_check(result.frame[0, 0] @ result.frame[0, 0].T, np.eye(3))
    _reference_check(result.gradient[0, 0], _differentiate(points, weights) * np.array(locks)[:, None, None, None])
    _reference_check(result.error[0, 0], (frame[:2] - case['target_frame'][0, 0]) * np.array(locks)[:, None])


def _world_turn(frame, target, locks):
    if locks.all():
        desired = np.vstack((target, np.cross(*target)))
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, (desired.T @ frame).ravel())
        turn = np.empty(3)
        mujoco.mju_quat2Vel(turn, quat, 1.)
        return turn
    source, goal = frame[:2][locks][0], target[locks][0]
    axis = np.cross(source, goal)
    sine = np.linalg.norm(axis)
    return axis * np.arctan2(sine, source @ goal) / sine if sine else np.zeros(3)


def _replay(case):
    start = case['position'].astype(float)
    dt = float(case['timestep'])
    moving = case['inv_mass'] > 0
    free = start.copy()
    free[moving] += dt * (case['velocity'][moving].astype(float) + dt * case['acceleration'][moving].astype(float))
    final = free.copy()
    correction = np.zeros((*case['constraint_valid'].shape, case['nodes'].shape[1], 3))
    for env, current in enumerate(final):
        for _ in range(case['iterations']):
            before = current.copy()
            # A group's displacement is scaled by the reciprocal of the largest solved-group count among its nodes:
            # the plain sum over-shoots a node with several groups, which diverges on a mesh, and one scale per group
            # keeps its displacement a rotation step.
            moves = np.zeros_like(current)
            counts = np.zeros(len(current))
            rows = []
            for group, indices in enumerate(case['nodes']):
                locks = case['locked'][env, group]
                if not case['constraint_valid'][env, group] or not locks.any():
                    continue
                points = before[indices]
                weights = case['weights'][env, group].astype(float)
                frame = _basis(points, weights)
                turn = _world_turn(frame, case['target_frame'][env, group].astype(float), locks)
                desired = np.cross(turn, frame[:2][locks]).ravel()
                jacobian = _differentiate(points, weights)[locks].reshape(len(desired), -1)
                root = np.repeat(np.sqrt(case['inv_mass'][env, indices].astype(float)), 3)
                step = np.linalg.lstsq(jacobian * root, desired, rcond=None)[0]
                rows.append((group, indices, (root * step).reshape(points.shape)))
                counts[indices] += bool(np.any(jacobian * root))
            for group, indices, delta in rows:
                delta = delta / max(counts[indices].max(), 1)
                correction[env, group] += delta
                moves[indices] += delta
            current += moves
    return free, final, (final - start) / dt, correction


@pytest.mark.parametrize('count, rounds', [(1, 1), (7, 4), (129, 3)])
def test_shared_projection(dtype, count, rounds):
    case = _reference_case(dtype, count, 2)
    case['iterations'] = rounds
    case['velocity'][:, 1, 2] = np.linspace(-.25, .25, count)
    case['acceleration'][:, 3, 1] = .125
    case['inv_mass'][1::3, 0] = 0
    case['locked'][1::4, 0, 0] = False
    case['locked'][2::4, 1, 1] = False
    case['constraint_valid'][3::5, 1] = False
    free, final, speed, correction = _replay(case)
    result = pbd_frame_alignment(**case)
    assert all(field.dtype == dtype for field in result)
    _reference_check(result.predicted_position, free)
    _reference_check(result.position, final)
    _reference_check(result.correction, correction)
    _reference_check(result.velocity, speed, (np.abs(final) + np.abs(case['position'])) / case['timestep'], rounds)
    fixed = case['inv_mass'] == 0
    _reference_exact(result.position[fixed], case['position'][fixed])
    _reference_exact(result.velocity[fixed], np.zeros_like(result.velocity[fixed]))


@pytest.mark.parametrize('locks', [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize('matrix', [[[0, -1, 0], [0, 0, 1], [-1, 0, 0]],
                                    [[.36, -.48, .8], [.8, .6, 0], [-.48, .64, .6]]])
def test_rigid_transform(dtype, locks, matrix):
    case = _reference_case(dtype, groups=2)
    case['iterations'] = 3
    case['locked'][:] = locks
    case['velocity'][0, 1] = [.125, -.25, .125]
    case['acceleration'][0, 3] = [0, 0, .25]
    rotation = np.array(matrix, dtype)
    shift = np.array([.25, -.5, .125], dtype)
    original = pbd_frame_alignment(**case)
    for field in ('position', 'velocity', 'acceleration', 'target_frame'):
        case[field] = case[field] @ rotation.T
    case['position'] += shift
    transformed = pbd_frame_alignment(**case)
    for name in ('position', 'predicted_position', 'velocity', 'frame', 'error', 'correction'):
        expected = getattr(original, name).astype(float) @ rotation.T
        if name in ('position', 'predicted_position'):
            expected += shift
        _reference_check(getattr(transformed, name), expected)
    blocks = original.gradient.astype(float).swapaxes(-3, -2)
    _reference_check(transformed.gradient.swapaxes(-3, -2), rotation @ blocks @ rotation.T)


@pytest.mark.parametrize('axis', [0, 1])
def test_single_axis_quarter_turn(dtype, axis):
    case = _reference_case(dtype)
    case['weights'][:] = np.eye(3, 4)
    case['inv_mass'][:] = 0
    case['inv_mass'][0, axis + 1] = 2
    case['locked'][0, 0, 1 - axis] = False
    case['target_frame'][0, 0, 1 - axis] = np.nan
    case['target_frame'][0, 0, axis] = [0, 0, 1]
    result = pbd_frame_alignment(**case)
    expected = case['position'].astype(float)
    expected[0, axis + 1, 2] = np.pi
    _reference_check(result.position, expected)
    _reference_check(result.velocity, (expected - case['position']) * 2)


@pytest.mark.parametrize('target', [[[-1, 0, 0], [0, -1, 0]], [[0, 1, 0], [1, 0, 0]]])
def test_half_turn(dtype, target):
    case = _reference_case(dtype)
    case['weights'][:] = np.eye(3, 4)
    case['target_frame'][:] = target
    case['iterations'] = 10
    result = pbd_frame_alignment(**case)
    _reference_check(result.frame[0, 0, :2], target)


def test_mobile_rank_one(dtype):
    case = _reference_case(dtype)
    case['weights'][:] = np.eye(3, 4)
    case['inv_mass'][:] = 0
    case['inv_mass'][0, 2] = .5
    case['target_frame'][:] = [[0, 1, 0], [0, 0, 1]]
    result = pbd_frame_alignment(**case)
    expected = case['position'].astype(float)
    expected[0, 2, 2] = 2 * (2 * np.pi / 3) / np.sqrt(3)
    _reference_check(result.position, expected)
    _reference_exact(result.position[:, :2], case['position'][:, :2])


@pytest.mark.parametrize('axis', [0, 1])
def test_single_antipode(dtype, axis):
    case = _reference_case(dtype)
    case['weights'][:] = np.eye(3, 4)
    case['locked'][0, 0, 1 - axis] = False
    case['target_frame'][0, 0, axis] *= -1
    case['iterations'] = 10
    result = pbd_frame_alignment(**case)
    _reference_check(result.frame[0, 0, axis], case['target_frame'][0, 0, axis])


def test_empty_groups(dtype):
    case = _reference_case(dtype, groups=0)
    case['velocity'][:] = .25
    case['acceleration'][:] = -.125
    result = pbd_frame_alignment(**case)
    _reference_exact(result.position, case['position'] + .09375)
    _reference_exact(result.velocity, np.full_like(case['velocity'], .1875))
    assert result.gradient.shape == (1, 0, 2, 3, 4, 3)


@pytest.mark.parametrize('mode', ['aligned', 'collinear', 'collapsed', 'fixed', 'disabled', 'padding', 'unlocked'])
def test_no_update(dtype, mode):
    case = _reference_case(dtype)
    case['iterations'] = 3
    if mode == 'aligned':
        case['weights'][:] = np.eye(3, 4)
        case['position'][0, 2, 0] = 1
    elif mode == 'collinear':
        case['position'][0, :, :] = np.arange(5)[:, None] * np.array([1, -2, 3])
    elif mode == 'collapsed':
        case['weights'][:, :, 1] = case['weights'][:, :, 0]
    elif mode == 'fixed':
        case['inv_mass'][:] = 0
        case['velocity'][:] = 1
    else:
        case['weights'][:] = np.nan
        case['target_frame'][:] = np.nan
        if mode == 'disabled':
            case['constraint_valid'][:] = False
        elif mode == 'padding':
            case['valid'][0, 3] = False
            case['position'][0, 3] = np.nan
        else:
            case['locked'][:] = False
    with np.errstate(all='raise'):
        result = pbd_frame_alignment(**case)
    _reference_exact(result.position, np.where(case['valid'][..., None], case['position'], 0))
    _reference_exact(result.velocity, np.zeros_like(result.velocity))
    _reference_exact(result.correction, np.zeros_like(result.correction))
    if mode not in ('fixed', 'aligned'):
        for field in (result.frame, result.error, result.gradient):
            _reference_exact(field, np.zeros_like(field))


@pytest.mark.parametrize('field, value', [('iterations', -1), ('timestep', 0), ('nodes', [[0, 1, 1, 3]]),
                                          ('nodes', [[0, 1, 2, 5]]), ('weights', 0), ('target_frame', 1)])
def test_invalid_input(field, value):
    case = _reference_case(np.float64)
    if isinstance(case[field], np.ndarray):
        case[field][:] = value
    else:
        case[field] = value
    with pytest.raises(ValueError):
        pbd_frame_alignment(**case)


def _kernel_case(count, rounds=2):
    position = np.tile(np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [1, 1, 1], [2, 2, 0]], np.float32),
                       (count, 1, 1))
    weights = np.array([[.75, 0, 0, .25], [.125, .75, 0, .125], [0, .25, .5, .25]], np.float32)
    target = np.array([[[1, 0, 0], [0, 1, 0]], [[0, 1, 0], [-1, 0, 0]]], np.float32)
    return dict(timestep=np.float32(.5), position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position),
                inv_mass=np.tile(np.array([1, 2, .5, 1, 1], np.float32), (count, 1)),
                nodes=np.array([[0, 1, 2, 3], [1, 4, 0, 3]]), weights=np.tile(weights, (count, 2, 1, 1)),
                target_frame=np.tile(target, (count, 1, 1, 1)), locked=np.ones((count, 2, 2), bool),
                valid=np.ones((count, 5), bool), constraint_valid=np.ones((count, 2), bool), iterations=rounds)


def _kernel_exact(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def _kernel_check(case, actual, expected):
    fixed = ~case['valid'] | (case['inv_mass'] == 0)
    inactive = ~np.any(expected.frame, axis=(-2, -1))
    still = ~np.any(expected.correction, axis=(-2, -1))
    for name, got, want in zip(FrameAlignment._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        if name in FrameAlignment._fields[:3]:
            exact = fixed | still.all(axis=1)[:, None]
        elif name == 'correction':
            exact = fixed[:, case['nodes']] | still[..., None]
        elif name == 'frame':
            exact = inactive
        else:
            exact = inactive[..., None] | ~case['locked']
        _kernel_exact(got[exact], want[exact])
        value = want.astype(float)
        error = np.abs(got - value)
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(value))
        ratio = error / bound
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, got[worst], want[worst], ratio.max())


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path):
    from neuron_sim.runtime.conv import CAPACITY

    calls = 0

    def launch(kernel, case):
        nonlocal calls
        count = len(case['position'])
        data = SimpleNamespace(**case, nenv=count)
        data.timestep = np.full((count, 3), case['timestep'], np.float32)
        assert kernel.writes == FrameAlignment._fields and 0 < kernel.sbuf_peak <= CAPACITY
        chunks = []
        for args in kernel.batches(data):
            if request.param == 'nki':
                outputs = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / str(calls)
                folder.mkdir()
                compile_kernel = compiled.namespace()['compile_trn2']
                neff, outputs = compile_kernel(kernel.function, *args, artifacts_dir=str(folder),
                                               simulate_compiled=True)
                stats = (folder / 'sg00' / 'instruction_stats.txt').read_text()
                assert Path(neff).stat().st_size > 0 and 'TENSOR_TENSOR' in stats
            calls += 1
            assert len(outputs) == 7
            chunks.append(outputs)
        assert len(chunks) == (count + 127) // 128
        expected = pbd_frame_alignment(**case)
        fields = []
        for parts, want in zip(zip(*chunks, strict=True), expected, strict=True):
            full = np.concatenate(parts).reshape(-1, *want.shape[1:])
            _kernel_exact(full[count:], np.broadcast_to(full[0], full[count:].shape))
            fields.append(full[:count])
        actual = FrameAlignment(*fields)
        _kernel_check(case, actual, expected)
        return actual, expected

    return launch


def _build(case):
    from neuron_sim.pbd.shape.pbd_frame_alignment import kernel as alignment

    return alignment.build(case['nodes'], case['position'].shape[1], case['iterations'])


def test_changed_geometry(run):
    case = _kernel_case(1)
    kernel = _build(case)
    previous, _ = run(kernel, case)
    for index, locks in enumerate(((True, False), (False, True))):
        case['position'][0, 2] += [.25, -.25, .5]
        case['locked'][:, 0] = locks
        case['target_frame'][0, 0, index] = [.6, 0, .8]
        case['target_frame'][0, 0, 1 - index] = np.nan
        current, _ = run(kernel, case)
        assert not np.array_equal(current.frame, previous.frame)
        assert not np.array_equal(current.correction, previous.correction)
        previous = current


def test_shared_tail(run):
    case = _kernel_case(129)
    case['velocity'][:, 1, 2] = np.linspace(-.25, .25, 129)
    case['acceleration'][:, 3, 1] = .125
    case['inv_mass'][1::3, 0] = 0
    case['locked'][1::4, 0, 0] = False
    case['locked'][2::4, 1, 1] = False
    case['constraint_valid'][3::5, 1] = False
    case['constraint_valid'][-1] = True
    actual, expected = run(_build(case), case)
    assert np.any(actual.correction[-1, 0, 1]) and np.any(actual.correction[-1, 1, 0])
    for name in ('frame', 'correction', 'position'):
        wrong = getattr(actual, name).copy()
        if name == 'frame':
            wrong[-1, 0, 2] *= -1
        elif name == 'correction':
            wrong[-1, 0, 1] = 0
        else:
            wrong[-1, 1] -= actual.correction[-1, 1, 0]
        with pytest.raises(AssertionError):
            _kernel_check(case, actual._replace(**{name: wrong}), expected)


def test_prediction_only(run):
    case = _kernel_case(7, 0)
    case['velocity'][:] = [.25, -.5, .125]
    case['acceleration'][:, 2] = [.25, .125, -.25]
    case['inv_mass'][:, 1] = 0
    case['position'][:, 1, 1] = -0.
    actual, _ = run(_build(case), case)
    _kernel_exact(actual.position, actual.predicted_position)
    assert np.any(actual.gradient)


@pytest.mark.parametrize('mode', ['collinear', 'repeated', 'masked', 'fixed'])
def test_no_response(run, mode):
    case = _kernel_case(7)
    if mode == 'collinear':
        case['position'][:] = np.arange(5)[:, None] * np.array([1, -2, 3])
    elif mode == 'repeated':
        case['weights'][::2, :, 1] = case['weights'][::2, :, 0]
        case['weights'][1::2, :, 2] = case['weights'][1::2, :, 1]
    elif mode == 'masked':
        case['constraint_valid'][::3] = False
        case['locked'][1::3] = False
        case['valid'][2::3, 3] = False
        case['position'][~case['valid']] = np.nan
        case['inv_mass'][~case['valid']] = np.nan
        case['weights'][:] = case['target_frame'][:] = np.nan
    else:
        case['inv_mass'][:] = 0
        case['velocity'][:] = case['acceleration'][:] = np.nan
        case['position'][:, 1, 2] = -0.
    actual, _ = run(_build(case), case)
    _kernel_exact(actual.position, actual.predicted_position)
    assert not np.any(actual.correction)
    assert bool(np.any(actual.error)) == (mode == 'fixed')


def test_rank_deficient(run):
    case = _kernel_case(7, 1)
    case['constraint_valid'][:, 1] = False
    case['weights'][:] = np.eye(3, 4)
    case['inv_mass'][:] = 0
    case['inv_mass'][np.arange(7), np.arange(7) % 3] = .5
    case['target_frame'][:, 0] = [[0, 1, 0], [0, 0, 1]]
    case['locked'][3:5, 0, 0] = False
    case['locked'][5:, 0, 1] = False
    actual, _ = run(_build(case), case)
    assert np.any(actual.correction[2]) and not np.any(actual.correction[5])


def test_triangle_quarter_turn(run):
    case = _kernel_case(2, 1)
    case['nodes'] = np.array([[0, 1, 2]])
    case['weights'] = np.tile(np.eye(3, dtype=np.float32), (2, 1, 1, 1))
    case['target_frame'] = np.full((2, 1, 2, 3), np.nan, np.float32)
    case['locked'] = np.eye(2, dtype=bool)[:, None]
    case['target_frame'][case['locked']] = [0, 0, 1]
    case['constraint_valid'] = np.ones((2, 1), bool)
    case['inv_mass'][:] = 0
    case['inv_mass'][[0, 1], [1, 2]] = 2
    actual, _ = run(_build(case), case)
    rise = actual.correction[[0, 1], 0, [1, 2], 2]
    assert np.all(np.abs(rise.astype(float) - np.pi) <= 16 * np.finfo(np.float32).eps * (1 + np.pi))


def test_antipodes(run):
    case = _kernel_case(7, 1)
    case['constraint_valid'][:, 1] = False
    case['weights'][:] = np.eye(3, 4)
    case['target_frame'][:, 0] *= -1
    case['locked'][0, 0, 0] = case['locked'][1, 0, 1] = False
    case['target_frame'][2, 0] = [[0, 1, 0], [1, 0, 0]]
    case['target_frame'][3, 0, 0] *= -1
    case['target_frame'][4, 0, 1] *= -1
    case['target_frame'][5, 0] *= -1
    actual, _ = run(_build(case), case)
    assert np.all(np.any(actual.correction[:5], axis=(1, 2, 3)))
    assert not np.any(actual.correction[5])
