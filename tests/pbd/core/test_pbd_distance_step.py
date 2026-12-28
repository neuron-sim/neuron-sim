"""Independent scalar checks for prediction, distance rounds and recovery, then whole-step checks of the kernel
shared by NKI simulation and scheduled-program replay.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.core.pbd_distance_step.reference import DistanceStep, pbd_distance_step
from tests.support import fixtures as testing


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference(timestep, position, velocity, acceleration, inv_mass, rest_length,
               endpoints, valid, constraint_valid, iterations):
    dt = float(timestep)
    predicted = np.zeros(position.shape, np.float64)
    for env, particle in np.ndindex(valid.shape):
        if not valid[env, particle]:
            continue
        for axis in range(3):
            index = env, particle, axis
            predicted[index] = position[index]
            if inv_mass[env, particle] > 0:
                predicted[index] += dt * float(velocity[index]) + dt**2 * float(acceleration[index])

    current = predicted.copy()
    for env in range(len(position)):
        for _ in range(iterations):
            moved, hits, rows = np.zeros_like(current[env]), np.zeros(len(current[env])), []
            for edge, (left, right) in enumerate(endpoints):
                if not (constraint_valid[env, edge] and valid[env, left] and valid[env, right]):
                    continue
                delta = [current[env, right, axis] - current[env, left, axis] for axis in range(3)]
                distance = math.sqrt(sum(component**2 for component in delta))
                first, second = float(inv_mass[env, left]), float(inv_mass[env, right])
                if distance == 0 or first + second == 0:
                    continue
                scale = (1 - float(rest_length[env, edge]) / distance) / (first + second)
                hits[left] += first > 0
                hits[right] += second > 0
                rows.append((left, right, first, second, scale, delta))
            # Each pair's correction is scaled by the reciprocal of the larger solvable-pair count of its movable
            # ends, then summed: the plain sum over-shoots, and one scale per pair keeps its momentum balanced.
            for left, right, first, second, scale, delta in rows:
                scale /= max(hits[left], hits[right])
                for axis, component in enumerate(delta):
                    moved[left, axis] += first * scale * component
                    moved[right, axis] -= second * scale * component
            current[env] += moved
    recovered = np.zeros_like(current)
    for index in np.ndindex(position.shape):
        if valid[index[:2]] and inv_mass[index[:2]] > 0:
            recovered[index] = (current[index] - float(position[index])) / dt
    return predicted, current, recovered


def _inputs(dtype, masses, edges, rounds=3, nenv=1):
    rng = np.random.default_rng(6006)
    shape = (nenv, len(masses), 3)
    position, velocity, acceleration = rng.uniform(-1, 1, (3, *shape)).astype(dtype)
    return dict(timestep=0.25, position=position, velocity=velocity, acceleration=acceleration,
                inv_mass=np.tile(np.array(masses, dtype), (nenv, 1)),
                rest_length=rng.uniform(0.5, 1.5, (nenv, len(edges))).astype(dtype),
                endpoints=np.array(edges, np.int32).reshape(-1, 2), valid=np.ones(shape[:2], bool),
                constraint_valid=np.ones((nenv, len(edges)), bool), iterations=rounds)


def _check(inputs, expected=None):
    if expected is None:
        expected = _reference(**inputs)
    snapshots = {name: value.copy() for name, value in inputs.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        result = pbd_distance_step(**inputs)
    for name, snapshot in snapshots.items():
        np.testing.assert_array_equal(inputs[name], snapshot, strict=True)
    dtype = inputs['position'].dtype
    for field, actual, reference in zip(('qpos', 'qpos', 'qvel'), result, expected, strict=True):
        testing.assert_fields({field: actual}, {field: reference}, 'integrate_euler', dtype=dtype)
    fixed = inputs['valid'] & (inputs['inv_mass'] == 0)
    for positions in (result.predicted_position, result.position):
        np.testing.assert_array_equal(positions[fixed], inputs['position'][fixed])
        np.testing.assert_array_equal(positions[~inputs['valid']], 0)
    np.testing.assert_array_equal(result.velocity[fixed | ~inputs['valid']], 0)
    assert not np.shares_memory(result.predicted_position, result.position)
    return result


@pytest.mark.parametrize('masses', [(1, 1), (0.25, 3), (0, 2), (1, 0), (0, 0)])
def test_pair(dtype, masses):
    _check(_inputs(dtype, masses, [(0, 1)]))


def test_chain_commits_each_round(dtype):
    inputs = _inputs(dtype, [1, 1, 1], [(0, 1), (1, 2)])
    for name in ('position', 'velocity', 'acceleration'):
        inputs[name].fill(0)
    inputs['position'][0, :, 0] = [0, 4, 6]
    inputs['rest_length'].fill(1)
    # Both pairs share particle 1 (two pairs), so each pair's correction is halved: round one moves (0, 1) by
    # +-1.5 / 2 and (1, 2) by +-0.5 / 2, round two by +-0.875 / 2 and +-0.625 / 2; the sum of positions stays 10.
    for rounds, target in enumerate(([0, 4, 6], [0.75, 3.5, 5.75], [1.1875, 3.375, 5.4375])):
        inputs['iterations'] = rounds
        result = _check(inputs)
        np.testing.assert_array_equal(result.position[0, :, 0], target)
        np.testing.assert_array_equal(result.predicted_position, inputs['position'])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_triangle(dtype, nenv):
    inputs = _inputs(dtype, [1, 2, 0.5], [(0, 1), (1, 2), (2, 0)], nenv=nenv)
    inputs['constraint_valid'][1::3, 1] = False
    inputs['inv_mass'][2::3, 0] = 0
    inputs['rest_length'][-1, 2] = 0.75
    _check(inputs)


def test_invalid_endpoint_disables_pair(dtype):
    inputs = _inputs(dtype, [1, 2, 3], [(0, 1), (1, 2)], nenv=7)
    inputs['valid'][::2, 1] = False
    for name in ('position', 'velocity', 'acceleration', 'inv_mass'):
        inputs[name][::2, 1] = np.nan
    result = _check(inputs)
    np.testing.assert_array_equal(result.position[::2], result.predicted_position[::2])


@pytest.mark.parametrize('withdraw', [False, True])
def test_two_steps(dtype, withdraw):
    inputs = _inputs(dtype, [1, 0.5, 2], [(0, 1), (1, 2)], nenv=7)
    first = _reference(**inputs)
    result = _check(inputs, first)
    if withdraw:
        inputs['constraint_valid'].fill(False)
    second = _reference(**{**inputs, 'position': first[1], 'velocity': first[2]})
    inputs.update(position=result.position, velocity=result.velocity)
    result = _check(inputs, second)
    if withdraw:
        np.testing.assert_array_equal(result.position, result.predicted_position)


@pytest.mark.parametrize('case', ['zero_rounds', 'empty', 'coincident'])
def test_free_motion(dtype, case):
    inputs = _inputs(dtype, [2, 0.5], [] if case == 'empty' else [(0, 1)])
    if case == 'zero_rounds':
        inputs['iterations'] = 0
    if case == 'coincident':
        for name in ('position', 'velocity', 'acceleration'):
            inputs[name][:, 1] = inputs[name][:, 0]
    result = _check(inputs)
    np.testing.assert_array_equal(result.position, result.predicted_position)


def test_recover_only_representable_motion(dtype):
    inputs = _inputs(dtype, [1, 1], [(0, 1)], rounds=0)
    inputs['position'].fill(1)
    inputs['velocity'].fill(np.finfo(dtype).eps)
    inputs['acceleration'].fill(0)
    result = pbd_distance_step(**inputs)
    np.testing.assert_array_equal(result.position, inputs['position'])
    np.testing.assert_array_equal(result.velocity, 0)


@pytest.mark.parametrize('field, value', [('timestep', 0), ('timestep', -1), ('timestep', np.inf),
                                         ('iterations', -1), ('iterations', 1.5), ('iterations', True)])
def test_invalid_budget_or_timestep(dtype, field, value):
    inputs = _inputs(dtype, [1, 1], [(0, 1)])
    inputs[field] = value
    with pytest.raises(ValueError):
        pbd_distance_step(**inputs)


CASES = {
    'pair': (2, [(0, 1)], 1),
    'chain_one': (3, [(0, 1), (1, 2)], 1),
    'chain_two': (3, [(0, 1), (1, 2)], 2),
    'triangle': (3, [(0, 1), (1, 2), (2, 0)], 3),
}


def frame(case, nenv):
    particles, edges, rounds = CASES[case]
    rng = np.random.default_rng(106)
    position, velocity, acceleration = rng.uniform(-.25, .25, (3, nenv, particles, 3)).astype(np.float32)
    position[:, :, 0] += np.arange(particles) * .5
    mass = np.tile(np.array([.5, 2, 1][:particles], np.float32), (nenv, 1))
    valid = np.ones_like(mass, bool)
    rest = rng.uniform(.25, .75, (nenv, len(edges))).astype(np.float32)
    enabled = np.ones_like(rest, bool)
    mass[1::7, 0] = 0
    mass[2::7] = 0
    mass[-1] = mass[0]
    valid[3::7, 1] = False
    for field in (position, velocity, acceleration, mass):
        field[~valid] = np.nan
    enabled[4::7, 0] = False
    rest[~enabled] = np.inf
    for field in (position, velocity, acceleration):
        field[5::7] = field[5::7, :1]
    if case.startswith('chain'):
        position[0] = velocity[0] = acceleration[0] = 0
        position[0, :, 0] = [0, 4, 6]
        mass[0] = rest[0] = 1
    return dict(timestep=np.float32(.5), position=position, velocity=velocity, acceleration=acceleration,
                inv_mass=mass, rest_length=rest, endpoints=np.asarray(edges, np.int32), valid=valid,
                constraint_valid=enabled, iterations=rounds)


def build(inputs):
    from neuron_sim.pbd.core.pbd_distance_step import kernel as step

    return step.build((inputs['position'].shape[1], inputs['endpoints'], inputs['iterations']))


def batches(kernel, inputs):
    nenv = len(inputs['position'])
    data = SimpleNamespace(nenv=nenv, **inputs)
    data.timestep = np.broadcast_to(data.timestep, (nenv, 3))
    return kernel.batches(data)


def check(kernel, launch, inputs, label):
    chunks = [launch(*args) for args in batches(kernel, inputs)]
    return compare(chunks, inputs, label)


def compare(chunks, inputs, label):
    nenv, particles = inputs['valid'].shape
    expected = pbd_distance_step(**inputs)
    assert len(chunks) == (nenv + 127) // 128
    result = []
    for name, parts, reference in zip(DistanceStep._fields, zip(*chunks, strict=True), expected, strict=True):
        for tile in parts:
            assert tile.shape == (128, 1, particles, 3) and tile.dtype == np.float32
        actual = np.concatenate(parts)[:nenv, 0]
        result.append(actual)
        for predicate in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(predicate(actual), predicate(reference))
        finite = np.isfinite(reference)
        ratio = np.zeros(reference.shape)
        target = reference[finite].astype(np.float64)
        ratio[finite] = abs(actual[finite] - target) / (abs(target) + 1)
        worst = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        assert ratio[worst] <= 16 * np.finfo(np.float32).eps, (label, name, worst, ratio[worst])
        stationary = ~inputs['valid'] | (inputs['inv_mass'] == 0)
        np.testing.assert_array_equal(actual[stationary], reference[stationary], strict=True)
    output = DistanceStep(*result)
    unchanged = (expected.position == expected.predicted_position).all(axis=-1)
    np.testing.assert_array_equal(output.position[unchanged], output.predicted_position[unchanged], strict=True)
    np.testing.assert_array_equal(output.position[unchanged], expected.position[unchanged], strict=True)
    np.testing.assert_array_equal(output.velocity[unchanged], expected.velocity[unchanged], strict=True)
    return output


def exercise(kernel, launch, case, nenv):
    inputs = frame(case, nenv)
    first = check(kernel, launch, inputs, case)
    if case.startswith('chain'):
        target = [0.75, 3.5, 5.75] if inputs['iterations'] == 1 else [1.1875, 3.375, 5.4375]
        np.testing.assert_array_equal(first.predicted_position[0, :, 0], [0, 4, 6])
        ratio = abs(first.position[0, :, 0] - target) / (np.abs(target) + 1)
        assert np.all(ratio <= 16 * np.finfo(np.float32).eps)
    assert np.any(first.position[0] != first.predicted_position[0])
    withdrawn = dict(inputs, constraint_valid=np.zeros_like(inputs['constraint_valid']))
    free = check(kernel, launch, withdrawn, case + '-withdraw')
    np.testing.assert_array_equal(free.position, first.predicted_position, strict=True)
    inputs.update(position=first.position, velocity=first.velocity, timestep=np.float32(.25))
    inputs['constraint_valid'][::2, -1] = False
    check(kernel, launch, inputs, case + '-next')
    if case == 'pair' and nenv > 1:
        bad = frame(case, nenv)
        bad['constraint_valid'][[0, -1]] = False
        bad['velocity'][0, 0, 0] = np.nan
        bad['velocity'][-1, 1, 1:] = [np.inf, -np.inf]
        check(kernel, launch, bad, case + '-nonfinite')


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_step(case, nenv):
    kernel = build(frame(case, nenv))
    exercise(kernel, kernel.simulate_batch, case, nenv)


@pytest.mark.simulator
@pytest.mark.parametrize('empty', [False, True])
def test_free_prediction(empty):
    inputs = frame('pair', 129)
    if empty:
        inputs.update(endpoints=np.empty((0, 2), np.int32), rest_length=np.empty((129, 0), np.float32),
                      constraint_valid=np.empty((129, 0), bool))
    else:
        inputs['iterations'] = 0
    kernel = build(inputs)
    check(kernel, kernel.simulate_batch, inputs, 'free')


@pytest.mark.simulator
@pytest.mark.parametrize('iterations', [-1, True, .5])
def test_invalid_rounds(iterations):
    from neuron_sim.pbd.core.pbd_distance_step import kernel as step

    with pytest.raises(ValueError, match='iteration'):
        step.build((2, [(0, 1)], iterations))
