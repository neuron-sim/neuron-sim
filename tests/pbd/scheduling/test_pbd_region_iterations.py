"""Independent per-environment replay of regional scan decisions and commits.

Check the complete state on both NKI execution levels.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.scheduling.pbd_region_iterations.reference import pbd_region_iterations
from neuron_sim.pbd.scheduling.pbd_region_iterations.reference import pbd_region_iterations as reference


def _chain(dtype, count=1):
    position = np.zeros((count, 4, 3), dtype=dtype)
    position[:, :, 0] = [0, 2, 4, 6]
    return dict(timestep=0.5, position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                inv_mass=np.ones((count, 4), dtype=dtype), rest_length=np.ones((count, 3), dtype=dtype),
                compliance=np.zeros((count, 3), dtype=dtype), endpoints=np.array([[0, 1], [1, 2], [2, 3]]),
                valid=np.ones((count, 4), bool), constraint_valid=np.ones((count, 3), bool),
                region_id=np.tile([2, 0, 1], (count, 1)), region_weight=np.ones((count, 3), dtype=dtype),
                min_rounds=np.zeros((count, 3), int), budget=np.full(count, 4), max_scans=5, tolerance=0.001)


def _reference(data, row):
    step = float(data['timestep'])
    start, speed, accel, mass, rest, compliance, weights = (
        data[key][row].astype(float) for key in ('position', 'velocity', 'acceleration', 'inv_mass',
                                                'rest_length', 'compliance', 'region_weight'))
    valid = data['valid'][row]
    minimum = data['min_rounds'][row]
    dynamic = valid & (mass > 0)
    points = start.copy()
    points[~valid] = 0
    points[dynamic] += step * (speed[dynamic] + step * accel[dynamic])
    predicted = points.copy()
    groups = [[] for _ in weights]
    for edge, (left, right) in enumerate(data['endpoints']):
        if data['constraint_valid'][row, edge] and valid[left] and valid[right]:
            groups[data['region_id'][row, edge]].append((edge, left, right))
    impulse = np.zeros_like(rest)
    absolute = np.zeros_like(rest)
    visits = np.zeros(len(rest), int)
    history = []
    threshold_points = 0
    comparisons = 0
    tolerance = data['tolerance']
    margin = 16 * np.finfo(data['position'].dtype).eps * (1 + tolerance)
    while True:
        pending = {}
        moves = {}
        for identity, edges in enumerate(groups):
            worst = -1.
            moves[identity] = []
            for edge, left, right in edges:
                vector = points[right] - points[left]
                distance = math.dist(points[right], points[left])
                if not distance or not (mass[left] or mass[right]):
                    continue
                softness = compliance[edge] / step**2
                defect = rest[edge] - distance - impulse[edge] * softness
                worst = max(worst, abs(defect) / (rest[edge] or 1.))
                amount = defect / (mass[left] + mass[right] + softness)
                moves[identity].append((edge, left, right, amount, vector * (amount / distance)))
            done = history.count(identity)
            if worst >= 0 and done >= minimum[identity]:
                comparisons += 1
                threshold_points += int(abs(worst - tolerance) < margin)
            if worst >= 0 and (done < minimum[identity] or worst > tolerance):
                tier = done if done < minimum[identity] else math.inf
                pending[identity] = (tier, -weights[identity] * worst, identity)
        if not pending or len(history) >= min(data['budget'][row], data['max_scans']):
            break
        winner = min(pending, key=pending.get)
        history.append(winner)
        # Each edge's change is scaled by the reciprocal of the largest solved-edge count at either end, for the
        # multiplier and the motion alike: the plain sum over-shoots a node with several edges, which diverges on
        # a mesh.
        summed = np.zeros_like(points)
        hits = np.zeros(len(points))
        for _, left, right, _, _ in moves[winner]:
            hits[[left, right]] += 1
        for edge, left, right, amount, shift in moves[winner]:
            share = 1 / max(hits[left], hits[right])
            amount, shift = amount * share, shift * share
            impulse[edge] += amount
            absolute[edge] += abs(amount)
            visits[edge] += 1
            summed[right] += mass[right] * shift
            summed[left] -= mass[left] * shift
        points += summed
    velocity = np.zeros_like(speed)
    velocity[dynamic] = (points[dynamic] - start[dynamic]) / step
    schedule = history + [-1] * (data['max_scans'] - len(history))
    rounds = [history.count(identity) for identity in range(len(groups))]
    unfinished = [identity in pending for identity in range(len(groups))]
    return (predicted, points, velocity, impulse, schedule, rounds, len(history), unfinished,
            (abs(points) + abs(start)) / step, absolute, visits, threshold_points, comparisons)


def _reference_check(data):
    for value in data.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    result = pbd_region_iterations(**data)
    references = (_reference(data, row) for row in range(len(data['position'])))
    expected = tuple(map(np.asarray, zip(*references, strict=True)))
    for actual, target in zip(result[4:], expected[4:8], strict=True):
        np.testing.assert_array_equal(actual, target)
    np.testing.assert_array_equal(result.rounds.sum(axis=1), result.used_budget)
    np.testing.assert_array_equal((result.schedule >= 0).sum(axis=1), result.used_budget)
    assert result.unfinished.dtype == np.bool_
    assert all(values.dtype.kind in 'iu' for values in result[4:7])
    dtype = data['position'].dtype
    scales = (abs(expected[0]), abs(expected[1]), expected[8], expected[9])
    ratios = []
    for index, (actual, target, scale) in enumerate(zip(result[:4], expected[:4], scales, strict=True)):
        assert actual.dtype == dtype and actual.shape == target.shape
        iterations = np.maximum(expected[10], 1) if index == 3 else 1
        bound = 16 * np.finfo(dtype).eps * iterations * (1 + scale)
        ratio = np.max(abs(actual.astype(float) - target) / bound, initial=0.)
        assert ratio <= 1, (index, ratio)
        ratios.append(float(ratio))
    near, total = expected[11].sum(), expected[12].sum()
    assert near * 100 <= total
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    for index in range(3):
        np.testing.assert_array_equal(result[index][fixed], expected[index][fixed])
    untouched = expected[10] == 0
    np.testing.assert_array_equal(result.multiplier[untouched], 0)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('budget', 'cap'), [(0, 4), (3, 0), (1, 5), (2, 5), (4, 5), (10, 5)])
def test_minimum_and_cap(dtype, budget, cap):
    data = _chain(dtype)
    data['min_rounds'][:] = [3, 1, 2]
    data['budget'][:] = budget
    data['max_scans'] = cap
    result = _reference_check(data)
    assert result.used_budget[0] == min(budget, cap)
    assert result.unfinished.any()
    if cap and budget:
        assert result.schedule[0, 0] == 0
    else:
        np.testing.assert_array_equal(result.position, data['position'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shared_node_boundaries(dtype):
    data = _chain(dtype, 2)
    data['constraint_valid'][:, 2] = False
    data['region_id'][:] = [[0, 0, -1], [0, 1, -1]]
    data['budget'][:] = [1, 2]
    result = _reference_check(data)
    # Row 0 scans both edges at once: node 1 is on both, so each edge takes half of its rigid change -1 / 2 (the
    # plain sum over-shoots a node with several edges, which diverges on a mesh). Row 1 scans them one at a time.
    np.testing.assert_array_equal(result.position[:, :, 0], [[0.25, 2, 3.75, 6], [0.5, 2.25, 3.25, 6]])
    np.testing.assert_array_equal(result.multiplier, [[-0.25, -0.25, 0], [-0.5, -0.75, 0]])
    np.testing.assert_array_equal(result.unfinished, [[True, False, False], [True, False, False]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_rescore_after_neighbor_commit(dtype):
    data = _chain(dtype)
    data['region_id'][:] = [0, 1, 2]
    data['region_weight'][:] = [2, 1, 1.25]
    data['budget'][:] = 2
    result = _reference_check(data)
    np.testing.assert_array_equal(result.schedule, [[0, 1, -1, -1, -1]])
    np.testing.assert_array_equal(result.unfinished, [[True, False, True]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_tolerance_and_satisfied_minimum(dtype):
    data = _chain(dtype, 3)
    data['constraint_valid'][:, 1:] = False
    data['rest_length'][:, 0] = 2
    data['position'][:, 1, 0] = [2, 2.125, 2.5]
    data['tolerance'] = 0.125
    data['min_rounds'][0, 2] = 2
    result = _reference_check(data)
    np.testing.assert_array_equal(result.used_budget, [2, 0, 1])
    assert not result.unfinished.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_normalized_priority_and_tie(dtype):
    data = _chain(dtype, 4)
    data['position'][:, :, 0] = [0, 6, 8, 10]
    data['rest_length'][:] = [4, 1, 1]
    data['region_weight'][:, 2] = [1, 2, 3, 3]
    data['region_id'][3] = [1, 2, 0]
    data['budget'][:] = 1
    np.testing.assert_array_equal(_reference_check(data).schedule[:, 0], [0, 0, 2, 2])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_peak_not_sum_and_minimum_priority(dtype):
    data = _chain(dtype, 3)
    data['region_id'][:] = [0, 0, 1]
    data['region_weight'][:, 1] = 1.5
    data['min_rounds'][1, 0] = 1
    data['min_rounds'][2] = [2, 2, 9]
    data['budget'][:] = [1, 1, 4]
    result = _reference_check(data)
    np.testing.assert_array_equal(result.schedule[:, 0], [1, 0, 1])
    np.testing.assert_array_equal(result.rounds[2], [2, 2, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_compliant_equilibrium_and_zero_weight(dtype):
    data = _chain(dtype, 3)
    data['constraint_valid'][:, 1:] = False
    data['compliance'][:, 0] = 0.25
    data['inv_mass'][:, 0] = 0
    data['region_weight'][:] = 0
    data['min_rounds'][1, 2] = 3
    data['rest_length'][2, 0] = 0
    result = _reference_check(data)
    np.testing.assert_array_equal(result.used_budget, [1, 3, 1])
    np.testing.assert_array_equal(result.multiplier[:, 0], [-0.5, -0.5, -1])
    assert not result.unfinished.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_multiplier_across_scans(dtype):
    data = _chain(dtype)
    data['region_id'][:] = [0, 0, 1]
    data['compliance'][:] = [0.5, 0, 0.25]
    data['min_rounds'][:] = [2, 1, 0]
    data['budget'][:] = 3
    result = _reference_check(data)
    np.testing.assert_array_equal(result.schedule[0, :3], [0, 1, 0])
    # Each edge's change is scaled by the reciprocal of the largest solved-edge count at either end (the plain sum
    # over-shoots a node with several edges, which diverges on a mesh). Node 1 has two edges in region 0, so the
    # first scan takes half of edge 0's -1 / (2 + 2) and half of edge 1's -1 / 2: edge 0's multiplier is -0.125,
    # node 0 moves to 0.125 and node 1 to 2 - 0.125 + 0.25 = 2.125. Edge 0 is then 2 long again, so the third
    # scan sees error 1 + 2 * -0.125 = 0.75 and adds half of -0.75 / 4 to its -0.125.
    assert result.multiplier[0, 0] == -0.21875


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_degenerate_and_reactivated(dtype):
    data = _chain(dtype, 2)
    data['position'][:, 1] = 0
    data['inv_mass'][:, 2:] = 0
    data['valid'][0, 1] = False
    data['region_id'][0, :2] = -1
    data['rest_length'][0, :2] = np.nan
    data['compliance'][0, :2] = np.nan
    data['min_rounds'][:] = 1
    result = _reference_check(data)
    np.testing.assert_array_equal(result.schedule[1, :2], [0, 2])
    assert not result.used_budget[0] and not result.unfinished[0].any()
    np.testing.assert_array_equal(result.position[0], data['position'][0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_empty(dtype):
    data = _chain(dtype)
    for key in ('region_weight', 'min_rounds', 'rest_length', 'compliance', 'region_id', 'constraint_valid'):
        data[key] = data[key][:, :0]
    data['endpoints'] = data['endpoints'][:0]
    assert not _reference_check(data).used_budget.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_mixed_replay(dtype, count):
    data = _chain(dtype, count)
    rng = np.random.default_rng(610)
    for key in ('position', 'velocity', 'acceleration'):
        data[key] += rng.uniform(-0.25, 0.25, data[key].shape).astype(dtype)
    for key, choices in [('inv_mass', [0, 0.5, 1, 2]), ('rest_length', [0.75, 1, 1.25]),
                         ('compliance', [0, 0.0625, 0.25]), ('region_weight', [0.5, 1, 2]),
                         ('min_rounds', [0, 1, 2]), ('region_id', [0, 1, 2])]:
        data[key][:] = rng.choice(choices, data[key].shape)
    data['budget'][:] = rng.integers(0, 8, count)
    data['valid'][:] = rng.random(data['valid'].shape) > 0.08
    data['constraint_valid'][:] = rng.random(data['constraint_valid'].shape) > 0.15
    _reference_check(data)


@pytest.mark.parametrize(('key', 'bad'), [('max_scans', True), ('max_scans', -1), ('budget', np.array([1.5])),
                                         ('region_id', np.array([[0, 1, 3]])), ('min_rounds', np.array([[0, -1, 0]])),
                                         ('region_weight', np.array([[0., np.inf, 1.]])), ('timestep', 0),
                                         ('compliance', np.array([[0., -1., 0.]])), ('tolerance', np.nan)])
def test_invalid_controls(key, bad):
    data = _chain(np.float64)
    data[key] = bad
    with pytest.raises(ValueError):
        pbd_region_iterations(**data)


def _kernel_check(data, actual):
    expected = reference(**data)
    replay = [_reference(data, row) for row in range(len(data['position']))]
    near, total = (sum(item[index] for item in replay) for index in (11, 12))
    assert near * 100 <= total
    for name, result, target in zip(expected._fields, actual, expected, strict=True):
        assert result.shape == target.shape and result.dtype == target.dtype
        if target.dtype != np.float32:
            np.testing.assert_array_equal(result, target, strict=True, err_msg=name)
            continue
        scale = abs(target.astype(float))
        if name == 'velocity':
            scale = (abs(expected.position.astype(float)) + abs(data['position'].astype(float))) / data['timestep']
        ratio = abs(result.astype(float) - target) / (16 * np.finfo(np.float32).eps * (1 + scale))
        assert ratio.max(initial=0) <= 1, name
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    for result, target in zip(actual[:3], expected[:3], strict=True):
        assert result[fixed].tobytes() == target[fixed].tobytes()
    untouched = np.asarray([item[10] for item in replay]) == 0
    assert actual.multiplier[untouched].tobytes() == expected.multiplier[untouched].tobytes()
    idle = expected.used_budget == 0
    for result, target in zip(actual[:4], expected[:4], strict=True):
        assert result[idle].tobytes() == target[idle].tobytes()
    np.testing.assert_array_equal(actual.rounds.sum(axis=1), actual.used_budget)
    np.testing.assert_array_equal((actual.schedule >= 0).sum(axis=1), actual.used_budget)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, monkeypatch, tmp_path):
    from neuron_sim.pbd.scheduling.pbd_region_iterations import kernel as regional

    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        from tests.support.compiled import compile_trn2

    def execute(data, kernel=None):
        model, packed = regional.prepare(**data)
        if kernel is None:
            kernel = regional.build(model)
        assert kernel.sbuf_peak <= 212984
        batches = []
        for args in kernel.batches(packed):
            if request.param == 'nki':
                outputs = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / str(len(list(tmp_path.iterdir())))
                folder.mkdir()
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            assert len(outputs) == 8
            for index, output in enumerate(outputs):
                assert output.shape[:2] == (128, 1)
                assert output.dtype == (np.float32 if index < 4 else np.int32)
            assert np.isin(outputs[-1], (0, 1)).all()
            batches.append(outputs)
        assert len(batches) == (packed.nenv + 127) // 128
        result = regional.unpack(batches, packed.nenv, data['position'].shape[1], len(data['endpoints']),
                                 data['region_weight'].shape[1], data['max_scans'])
        _kernel_check(data, result)
        return result, kernel

    return execute


def test_rebind_and_rescore(run):
    data = _chain(np.float32)
    data['budget'][:] = 0
    first, kernel = run(data)
    assert first.unfinished.all()
    data['region_id'][:] = [0, 1, 2]
    data['region_weight'][:] = [2, 1, 1.25]
    data['position'][:, :, 1] = 1
    data['budget'][:] = 2
    second, _ = run(data, kernel)
    np.testing.assert_array_equal(second.schedule, [[0, 1, -1, -1, -1]])
    np.testing.assert_array_equal(second.unfinished, [[True, False, True]])


def test_shared_and_tied(run):
    data = _chain(np.float32, 7)
    data['constraint_valid'][:, 2] = False
    data['region_id'][::2] = [0, 0, -1]
    data['region_id'][1::2] = [1, 0, -1]
    data['budget'][:] = [1, 1, 2, 3, 4, 5, 6]
    result, _ = run(data)
    assert result.schedule[1, 0] == 0
    assert result.position[0, 1, 0] == 2


def test_debt_and_compliance(run):
    data = _chain(np.float32, 7)
    data['region_id'][:] = [0, 0, 1]
    data['compliance'][:] = [.5, 0, .25]
    data['min_rounds'][:] = [2, 1, 9]
    data['region_weight'][1::2] = 0
    data['rest_length'][2:, 0] = 0
    data['budget'][:] = 3
    result, _ = run(data)
    np.testing.assert_array_equal(result.schedule[0, :3], [0, 1, 0])


def test_disabled_and_reactivated(run):
    data = _chain(np.float32, 7)
    data['position'][:, 1] = 0
    data['inv_mass'][:, 2:] = 0
    data['valid'][::2, 1] = False
    data['region_id'][::2, :2] = -1
    data['rest_length'][::2, :2] = np.nan
    data['compliance'][::2, :2] = np.nan
    data['min_rounds'][:] = 1
    result, _ = run(data)
    assert not result.used_budget[::2].any()
    np.testing.assert_array_equal(result.schedule[1, :2], [0, 2])


def test_zero_cap(run):
    data = _chain(np.float32)
    data['max_scans'] = 0
    data['acceleration'][0, 1, 1] = 2
    data['velocity'][0, 2, 2] = .25
    result, _ = run(data)
    assert result.schedule.shape == (1, 0) and result.unfinished.all()


def test_repeated_endpoint_and_early_stop(run):
    data = _chain(np.float32, 7)
    data['endpoints'] = np.array([[0, 1], [0, 2], [3, 0]])
    data['timestep'] = .25
    data['region_id'][:] = 0
    data['region_weight'] = data['region_weight'][:, :2]
    data['min_rounds'] = data['min_rounds'][:, :2]
    data['max_scans'] = 2
    data['budget'][0] = 1
    data['rest_length'][1::2] = [2, 4, 6]
    data['inv_mass'][2::2, 0] = 0
    result, _ = run(data)
    # Node 0 is on all three edges, so each edge's change is scaled by a third (the plain sum 0.5 + 1.5 + 2.5 = 4.5
    # over-shoots a node with several edges, which diverges on a mesh): node 0 moves by 4.5 / 3.
    assert result.position[0, 0, 0] == 1.5
    assert not result.used_budget[1::2].any()


def test_mixed_tail(run):
    data = _chain(np.float32, 129)
    rng = np.random.default_rng(161)
    for name in ('position', 'velocity', 'acceleration'):
        data[name] += rng.uniform(-.25, .25, data[name].shape).astype(np.float32)
    for name, choices in [('inv_mass', [0, .5, 1, 2]), ('rest_length', [.75, 1, 1.25]),
                          ('compliance', [0, .0625, .25]), ('region_weight', [.5, 1, 2]),
                          ('min_rounds', [0, 1, 2]), ('region_id', [0, 1, 2])]:
        data[name][:] = rng.choice(choices, data[name].shape)
    data['budget'][:] = rng.integers(0, 8, 129)
    data['valid'][:] = rng.random(data['valid'].shape) > .08
    data['constraint_valid'][:] = rng.random(data['constraint_valid'].shape) > .15
    run(data)


@pytest.mark.simulator
def test_nki_public_empty():
    from neuron_sim.pbd.scheduling.pbd_region_iterations import kernel as regional

    data = _chain(np.float32, 7)
    for key in ('region_weight', 'min_rounds', 'rest_length', 'compliance', 'region_id', 'constraint_valid'):
        data[key] = data[key][:, :0]
    data['endpoints'] = data['endpoints'][:0]
    _kernel_check(data, regional.pbd_region_iterations(**data))
    data['position'] = data['position'].astype(np.float64)
    with pytest.raises(TypeError):
        regional.pbd_region_iterations(**data)
