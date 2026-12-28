"""Independent hinge geometry and scalar Jacobi replay.

Compare resident hinge diagnostics and complete states against float32 snapshots.
"""

import math
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_dihedral.reference import _dihedral_corrections, _dihedral_gradients, pbd_dihedral


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _check(actual, reference, magnitude=None, rounds=1, difference=False):
    reference = np.asarray(reference, dtype=float)
    assert actual.shape == reference.shape
    scale = abs(reference) if magnitude is None else magnitude
    if actual.dtype == np.float32:
        unit = 16 * np.finfo(np.float32).eps
    else:
        assert actual.dtype == np.float64
        unit = 16 * np.finfo(float).eps ** (0.8 if difference else 1)
    ratio = abs(actual.astype(float) - reference) / (unit * rounds * (1 + scale))
    assert ratio.max() <= 1, ratio.max()


def _angle(points):
    start, end, left, right = points
    axis = end - start
    axis /= np.linalg.norm(axis)
    radial = left - start
    radial -= (radial @ axis) * axis
    opposite = start - right
    return math.atan2(opposite @ np.cross(axis, radial), opposite @ radial)


def _difference(points):
    step = np.finfo(float).eps ** 0.2
    result = np.empty_like(points)
    for index in np.ndindex(points.shape):
        delta = np.zeros_like(points)
        delta[index] = step
        samples = [_angle(points + offset * delta) for offset in (-2, -1, 1, 2)]
        result[index] = (samples[0] - samples[3] + 8 * (samples[2] - samples[1])) / (12 * step)
    return result


def _rotations(rng, count):
    quat = rng.standard_normal((count, 4))
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    vectors = quat[:, None, 1:]
    basis = np.eye(3)
    return basis + 2 * np.cross(vectors, np.cross(vectors, basis) + quat[:, :1, None] * basis)


def _case(dtype, count=1):
    rng = np.random.default_rng(13)
    base = np.array([[0, 0, 0], [2, 0, 0], [0.5, 1, 0], [1.5, -1, -0.5], [-0.5, 0.5, 1.5]])
    position = (base @ _rotations(rng, count)).astype(dtype)
    return dict(timestep=0.25, position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.tile(np.array([1, 2, 0.5, 1, 3], dtype), (count, 1)),
                valid=np.ones((count, 5), bool), hinges=np.array([[0, 1, 2, 3], [2, 0, 1, 4]]),
                rest_angle=np.tile(np.array([0.25, -1], dtype), (count, 1)),
                constraint_valid=np.ones((count, 2), bool), iterations=1)


@pytest.mark.parametrize('order', [[0, 1, 2, 3], [1, 0, 2, 3], [0, 1, 3, 2], [1, 0, 3, 2]])
def test_winding_and_gradients(dtype, order):
    points = _case(dtype, 7)['position'][:, order]
    angle, gradient, active = _dihedral_gradients(points)
    assert angle.dtype == gradient.dtype == dtype
    np.testing.assert_array_equal(active, True)
    _check(angle, [_angle(row) for row in points.astype(float)])
    _check(gradient, [_difference(row) for row in points.astype(float)], difference=True)


def _scalar(points, weights, target):
    """Differentiate tip azimuths, then balance torque and translation."""
    start, end, left, right = points
    edge = end - start
    axis = edge / np.linalg.norm(edge)
    gradient = np.zeros_like(points)
    torque = np.zeros(3)
    for index, tip, sign in ((2, left, -1), (3, right, 1)):
        arm = tip - start
        radial = arm - axis * (arm @ axis)
        gradient[index] = sign * np.cross(axis, radial) / (radial @ radial)
        torque += np.cross(arm, gradient[index])
    gradient[1] = np.cross(edge, torque) / (edge @ edge)
    gradient[0] = -gradient[1:].sum(axis=0)
    error = math.remainder(_angle(points) - float(target), math.tau)
    response = sum(weight * (grad @ grad) for weight, grad in zip(weights, gradient, strict=True))
    if not response:
        return error, np.zeros_like(points), False
    return error, -error * weights[:, None] * gradient / response, True


def _replay(case, rounds):
    original = case['position'].astype(float)
    mass = case['inv_mass'].astype(float)
    valid = case['valid']
    moving = valid & (mass > 0)
    dt = case['timestep']
    predicted = np.where(valid[..., None], original, 0)
    predicted[moving] += dt * (case['velocity'][moving].astype(float) + dt * case['acceleration'][moving].astype(float))
    current = predicted.copy()
    hinges = case['hinges']
    enabled = case['constraint_valid'] & valid[:, hinges].all(axis=-1)
    env, slot = np.nonzero(enabled)
    nodes = env[:, None], hinges[slot]
    dtype = case['position'].dtype
    for count in range(rounds + 1):
        result = pbd_dihedral(**(case | {'iterations': count}))
        assert all(field.dtype == dtype for field in result)
        _check(result.predicted_position, predicted)
        _check(result.position, current)
        speed = np.zeros_like(current)
        speed[moving] = (current[moving] - original[moving]) / dt
        _check(result.velocity, speed, (abs(current) + abs(original)) / dt, max(1, count))
        np.testing.assert_array_equal(result.position[~moving], predicted[~moving])
        np.testing.assert_array_equal(result.velocity[~moving], 0)
        if count == rounds:
            break
        # Each hinge's correction is scaled by the reciprocal of the largest solved-hinge count among its nodes and
        # the nodes move by the sum: the plain sum over-shoots a node with several hinges, which diverges on a mesh.
        total = np.zeros_like(current)
        counts = np.zeros(current.shape[:-1])
        errors, corrections, rows = [], [], []
        for row, hinge in zip(env, slot, strict=True):
            indices = hinges[hinge]
            error, correction, solved = _scalar(current[row, indices], mass[row, indices],
                                                case['rest_angle'][row, hinge])
            errors.append(error)
            corrections.append(correction)
            rows.append((row, indices, correction))
            counts[row, indices] += solved
        for row, indices, correction in rows:
            for node, delta in zip(indices, correction, strict=True):
                total[row, node] += delta / max(counts[row, indices].max(), 1)
        residual, delta, _ = _dihedral_corrections(result.position[nodes], case['inv_mass'][nodes],
                                                   case['rest_angle'][env, slot])
        assert residual.dtype == delta.dtype == dtype
        _check(residual, errors)
        _check(delta, corrections)
        current += total


@pytest.mark.parametrize('count,rounds', [(1, 1), (7, 2), (129, 4)])
def test_shared_rounds(dtype, count, rounds):
    case = _case(dtype, count)
    rng = np.random.default_rng(13)
    for name in ('position', 'velocity', 'acceleration'):
        case[name] += rng.uniform(-0.1, 0.1, case[name].shape).astype(dtype)
    case['rest_angle'] += rng.uniform(-0.2, 0.2, (count, 2)).astype(dtype)
    case['inv_mass'][1::3, 0] = 0
    case['constraint_valid'][2::5, 1] = False
    case['valid'][3::7, 3] = False
    snapshots = {name: value.copy() for name, value in case.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        _replay(case, rounds)
    for name, before in snapshots.items():
        np.testing.assert_array_equal(case[name], before, strict=True)


@pytest.mark.parametrize('sign', [-1, 1])
def test_wrap_branch(dtype, sign):
    case = _case(dtype)
    case['position'][0, :4] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, -sign * 0.125]]
    case['constraint_valid'][0, 1] = False
    case['rest_angle'][0, 0] = -sign * (math.pi - 0.1)
    _replay(case, 2)


def test_flat_shared_edge(dtype):
    case = _case(dtype)
    case['position'][0] = [[0, 0, 0], [2, 0, 0], [1, 1, 0], [1, -1, 0], [1, -2, 0]]
    case['hinges'][1] = [0, 1, 2, 4]
    case['inv_mass'][0] = [1, 0, 0, 0, 0]
    case['rest_angle'][0] = [0.5, -0.1875]
    result = pbd_dihedral(**case)
    # Node 0 gets (0, 0, 1/2) from the first hinge and (0, 0, -1/4) from the second; both hinges share nodes 0, 1
    # and 2 (two solved hinges each), so each hinge is scaled by 1/2 (the plain sum over-shoots a node with several
    # hinges, which diverges on a mesh) and node 0 moves by half their sum.
    np.testing.assert_array_equal(result.position[0, 0], [0, 0, 0.125])
    np.testing.assert_array_equal(result.velocity[0, 0], [0, 0, 0.5])


def test_degenerate_neighbor(dtype):
    case = _case(dtype)
    case['position'][0] = [[0, 0, 0], [2, 0, 0], [1, 1, 0], [1, -1, 0], [1, 0, 0]]
    case['hinges'][1] = [0, 1, 2, 4]
    case['inv_mass'][0] = [0, 0, 1, 1, 1]
    with np.errstate(all='raise'):
        result = pbd_dihedral(**case)
    np.testing.assert_array_equal(result.position[0, :, 2], [0, 0, -0.125, -0.125, 0])


@pytest.mark.parametrize('empty', [False, True])
def test_no_response(dtype, empty):
    case = _case(dtype, 8)
    points = case['position']
    points[:, 0] = [-0., 0, 0]
    points[:, 1] = [1, 0, 0]
    points[0, 1] = points[0, 0]
    points[1, 2] = [2, 0, 0]
    points[2, 3] = [-1, 0, 0]
    case['inv_mass'][3] = 0
    case['constraint_valid'][:, 1] = False
    case['constraint_valid'][4, 0] = False
    case['valid'][5, 2] = False
    points[5, 2] = np.nan
    case['rest_angle'][4:6] = np.nan
    points[6, 2:4] = [[0, 1, 0], [0, -1, 0]]
    case['inv_mass'][6] = [0, 1, 0, 0, 0]
    points[7, 2:4] = [[0, 1, 0], [0, 0, -1]]
    case['rest_angle'][7, 0] = math.pi / 2
    case['velocity'][:6, 4] = [0, 1, 2]
    if empty:
        case['hinges'] = case['hinges'][:0]
        for name in ('rest_angle', 'constraint_valid'):
            case[name] = case[name][:, :0]
    with np.errstate(all='raise'):
        result = pbd_dihedral(**(case | {'iterations': 3}))
    moving = case['valid'] & (case['inv_mass'] > 0)
    free = np.where(case['valid'][..., None], points, 0)
    free[moving] += case['velocity'][moving] * case['timestep']
    speed = np.zeros_like(points)
    speed[moving] = (free[moving] - points[moving]) / case['timestep']
    for actual, expected in zip(result, (free, free, speed), strict=True):
        assert np.isfinite(actual).all()
        assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize('field,value', [('iterations', -1), ('iterations', True), ('timestep', 0),
                                         ('timestep', np.inf), ('hinges', np.array([[0, 1, 2, 5]])),
                                         ('rest_angle', np.array([[np.nan, 0]]))])
def test_invalid_inputs(field, value):
    with pytest.raises(ValueError):
        pbd_dihedral(**(_case(np.float64) | {field: value}))


CASES = ('fold', 'reverse', 'swap', 'flat', 'wrap+', 'wrap-', 'turns', 'fixed', 'frozen', 'edge', 'first',
         'second', 'invalid', 'disabled', 'predict', 'shared', 'tail', 'half-turn', 'decimal', 'zero-gradient')


def make_case(name):
    count = {'shared': 7, 'tail': 129}.get(name, 1)
    case = _case(np.float32, count)
    points = case['position']
    weights = case['inv_mass']
    enabled = case['constraint_valid']
    if name in ('shared', 'tail', 'predict'):
        rng = np.random.default_rng(13)
        for field in ('position', 'velocity', 'acceleration'):
            case[field] += rng.uniform(-0.1, 0.1, points.shape).astype(np.float32)
        case['rest_angle'] += rng.uniform(-0.2, 0.2, enabled.shape).astype(np.float32)
        weights[1::3, 0] = 0
        enabled[2::5, 1] = False
        case['valid'][3::7, 3] = False
        case['iterations'] = {'shared': 2, 'tail': 3, 'predict': 0}[name]
        return case
    enabled[:, 1] = False
    if name == 'reverse':
        case['hinges'][0] = (1, 0, 2, 3)
    elif name == 'swap':
        case['hinges'][0] = (0, 1, 3, 2)
    elif name in ('flat', 'half-turn', 'zero-gradient'):
        points[0, :4] = [[0, 0, 0], [2, 0, 0], [1, 1, 0], [1, -1, 0]]
        if name == 'half-turn':
            case['rest_angle'][0, 0] = -np.pi
        if name == 'zero-gradient':
            points[0, 2:4, 0] = 0
            weights[:] = (0, 1, 0, 0, 0)
    elif name == 'decimal':
        case['timestep'] = 0.03
        case['velocity'][:, 2] = (0.3, -0.5, 1.25)
    elif name.startswith('wrap'):
        sign = 1 if name.endswith('+') else -1
        points[0, :4] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, -sign * 0.125]]
        case['rest_angle'][0, 0] = -sign * (np.pi - 0.1)
    elif name == 'turns':
        case['rest_angle'][0, 0] = -12345.75
    elif name == 'fixed':
        weights[:, :3] = 0
        case['velocity'][:, :3] = 1
        case['iterations'] = 2
    elif name == 'frozen':
        weights[:] = 0
        points[0, 0, 0] = -0.
    elif name in ('edge', 'first', 'second'):
        points[:, {'edge': 1, 'first': 2, 'second': 3}[name]] = points[:, 0]
        enabled[:, 1] = True
    elif name == 'invalid':
        case['valid'][:, 3] = False
        points[:, 3] = np.nan
        weights[:, 3] = np.nan
        case['rest_angle'][:] = np.nan
    elif name == 'disabled':
        enabled[:] = False
        case['rest_angle'][:] = np.nan
        case['velocity'][:, 1] = (1, 2, 3)
    return case


def _reference(case):
    result = pbd_dihedral(**case)
    angle = np.zeros_like(case['rest_angle'])
    error = np.zeros_like(angle)
    correction = np.zeros((*angle.shape, 4, 3), np.float32)
    active = np.zeros_like(angle, np.int32)
    solvable = np.zeros_like(active)
    if case['iterations']:
        previous = pbd_dihedral(**(case | {'iterations': case['iterations'] - 1}))
        hinges = case['hinges']
        rows, slots = np.nonzero(case['constraint_valid'] & case['valid'][:, hinges].all(axis=-1))
        nodes = rows[:, None], hinges[slots]
        points, weights = previous.position[nodes], case['inv_mass'][nodes]
        angle[rows, slots], gradients, active[rows, slots] = _dihedral_gradients(points)
        response = np.sum(weights * np.sum(gradients * gradients, axis=-1), axis=-1)
        solvable[rows, slots] = response > 0
        # The diagnostic is the applied correction: each hinge scaled by the reciprocal of the largest solved-hinge
        # count among its nodes.
        _, _, solved = _dihedral_corrections(points, weights, case['rest_angle'][rows, slots])
        count = np.zeros(case['valid'].shape, np.float32)
        np.add.at(count, nodes, np.broadcast_to(solved[:, None], solved.shape + (4,)).astype(np.float32))
        error[rows, slots], correction[rows, slots], _ = _dihedral_corrections(
            points, weights, case['rest_angle'][rows, slots], pbd_row_scale(count[nodes], np.float32))
    return (*result, angle, error, correction, active, solvable)


def check(case, launch, guard=nullcontext):
    from neuron_sim.pbd.core.pbd_dihedral import kernel
    count, particles = case['valid'].shape
    slots = len(case['hinges'])
    rounds = case['iterations']
    data = SimpleNamespace(**(case | {'nenv': count, 'timestep': np.full((count, 3), case['timestep'], np.float32)}))
    with guard():
        built = kernel.build(case['hinges'], particles, rounds)
        batches = [launch(built, args, index) for index, args in enumerate(built.batches(data))]
    assert len(batches) == (count + 127) // 128
    expected = _reference(case)
    stationary = ~case['valid'] | (case['inv_mass'] == 0)
    fields = zip(built.writes, zip(*batches, strict=True), expected, strict=True)
    for index, (name, parts, reference) in enumerate(fields):
        rows = particles if index < 3 else slots
        width = 3 if index < 3 else 12 if name == 'correction' else 1
        assert all(part.shape == (128, 1, rows, width) and part.dtype == reference.dtype for part in parts)
        actual = np.concatenate(parts)[:count].reshape(reference.shape)
        if reference.dtype == np.int32:
            np.testing.assert_array_equal(actual, reference, strict=True)
            continue
        if index < 3:
            assert actual[stationary].tobytes() == reference[stationary].tobytes()
            if not expected[-1].any() and rounds <= 1:
                assert actual.tobytes() == reference.tobytes()
        if name == 'correction':
            fixed = (case['inv_mass'][:, case['hinges']] == 0) | ~expected[-1].astype(bool)[..., None]
            np.testing.assert_array_equal(actual[fixed], 0.)
        target = reference.astype(float)
        scale = abs(target)
        steps = 1
        if name == 'recovered_velocity':
            original = np.where(case['valid'][..., None], case['position'], 0.)
            scale = (abs(expected[1].astype(float)) + abs(original.astype(float))) / case['timestep']
            steps = max(1, rounds)
        diff = abs(actual - target)
        ratio = diff / (16 * np.finfo(np.float32).eps * steps * (1 + scale))
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))


@pytest.mark.simulator
@pytest.mark.parametrize('name', CASES)
def test_simulated(name):
    from tests.support.kernel_contract_checks import simulator_only
    check(make_case(name), lambda built, args, index: built.simulate_batch(*args), simulator_only)


@pytest.mark.simulator
@pytest.mark.parametrize('empty', [False, True])
def test_public_step(empty):
    from neuron_sim.pbd.core.pbd_dihedral import kernel
    from tests.support.kernel_contract_checks import simulator_only
    case = make_case('shared')
    if empty:
        case['hinges'] = case['hinges'][:0]
        for field in ('rest_angle', 'constraint_valid'):
            case[field] = case[field][:, :0]
    expected = pbd_dihedral(**case)
    with simulator_only():
        result = kernel.pbd_dihedral(**case)
    for actual, reference in zip(result, expected, strict=True):
        assert actual.dtype == np.float32
        assert (abs(actual.astype(float) - reference) / (1 + abs(reference))).max() <= 16 * np.finfo(np.float32).eps
