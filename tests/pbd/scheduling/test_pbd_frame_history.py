"""Scalar replay and equilibrium checks for frame-to-frame XPBD, then the kernel against the reference.

The kernel cases replay independent XPBD chains in the NKI and lowered trn2 simulators.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.scheduling.pbd_frame_history.reference import pbd_frame_history
from neuron_sim.pbd.scheduling.pbd_frame_history.reference import pbd_frame_history as reference


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_case(dtype, count=1):
    position = np.tile(np.array([[0, 0, 0], [1.25, 0, 0], [2, 1, 0], [3, 1, 1]], dtype), (count, 1, 1))
    acceleration = np.zeros_like(position)
    acceleration[:, 1, 0] = 1
    return dict(timestep=dtype(0.5), position=position, velocity=np.zeros_like(position), acceleration=acceleration,
                inv_mass=np.tile(np.array([0, 1, 2, 0.5], dtype), (count, 1)), valid=np.ones((count, 4), bool),
                rest_length=np.ones((count, 1), dtype), compliance=np.full((count, 1), 0.25, dtype),
                constraint_valid=np.ones((count, 1), bool), endpoints=np.array([[0, 1]], np.int32),
                constraint_id=np.array([37]), iterations=2)


def _reference(timestep, position, velocity, acceleration, inv_mass, valid, endpoints, constraint_id,
               constraint_valid, compliance, rest_length, iterations, previous, warm_start):
    scalar = position.dtype.type
    predicted = np.zeros_like(position)
    final = np.zeros_like(position)
    speed = np.zeros_like(position)
    claimed = np.full(compliance.shape, -1, np.intp)
    seed = np.zeros_like(compliance)
    enabled = np.zeros_like(constraint_valid)
    result = np.zeros_like(compliance)
    records = []
    for env, points in enumerate(final):
        mass = inv_mass[env]
        moving = []
        for node in np.flatnonzero(valid[env]):
            points[node] = position[env, node]
            if mass[node] > 0:
                moving.append(node)
                for axis in range(3):
                    free_velocity = velocity[env, node, axis] + acceleration[env, node, axis] * timestep
                    points[node, axis] += free_velocity * timestep
        predicted[env] = points
        ids = constraint_id if constraint_id.ndim == 1 else constraint_id[env]
        keys = [(ids[index], frozenset(pair), rest_length[env, index], compliance[env, index] == 0)
                for index, pair in enumerate(endpoints)]
        tension = [scalar(0)] * len(keys)
        # Claims at the prediction; each seed then takes one over the largest number of claimed rows at its
        # movable nodes (the seed moves them all at once).
        hits = np.zeros(len(points))
        for index, (first, second) in enumerate(endpoints):
            if (iterations and warm_start and previous and keys[index] in previous[env]
                    and constraint_valid[env, index] and valid[env, first] and valid[env, second]
                    and mass[first] + mass[second] and np.linalg.norm(points[second] - points[first])):
                claimed[env, index] = previous[env][keys[index]][0]
                hits[[first, second]] += 1
        hits[mass == 0] = 0
        for sweep in range(iterations + 1):
            for index, (first, second) in enumerate(endpoints):
                if not (constraint_valid[env, index] and valid[env, first] and valid[env, second]):
                    continue
                direction = [points[second, axis] - points[first, axis] for axis in range(3)]
                distance = np.hypot(np.hypot(direction[0], direction[1]), direction[2])
                total = mass[first] + mass[second]
                if not distance or not total:
                    enabled[env, index] = False
                    continue
                softness = compliance[env, index]
                if not sweep:
                    if claimed[env, index] < 0:
                        continue
                    slot, old_dt, old_softness, force = previous[env][keys[index]]
                    pull = force * ((timestep / old_dt) ** 2 * 0.5)       # half the force-preserving seed
                    if softness:
                        pull *= old_softness / softness
                    pull *= scalar(1) / scalar(max(hits[first], hits[second], 1))
                    seed[env, index] = -pull
                else:
                    enabled[env, index] = True
                    alpha = softness / (timestep * timestep)
                    pull = (distance - rest_length[env, index] - alpha * tension[index]) / (total + alpha)
                tension[index] += pull
                for axis, component in enumerate(direction):
                    shift = component / distance * pull
                    if mass[first]:
                        points[first, axis] += mass[first] * shift
                    if mass[second]:
                        points[second, axis] -= mass[second] * shift
        row = {}
        for index in np.flatnonzero(enabled[env]):
            result[env, index] = scalar(0) - tension[index]
            row[keys[index]] = (index, timestep, compliance[env, index], tension[index])
        records.append(row)
        for node in moving:
            for axis in range(3):
                speed[env, node, axis] = (points[node, axis] - position[env, node, axis]) / timestep
    return (claimed, seed, predicted, final, speed, enabled, result), records


def _reference_advance(data, previous=None, warm=True):
    history, records = previous or (None, None)
    arrays = [value for value in (*data.values(), *(history or ())) if isinstance(value, np.ndarray)]
    snapshots = [value.copy() for value in arrays]
    with np.errstate(all='raise'):
        expected, records = _reference(**data, previous=records, warm_start=warm)
        step = pbd_frame_history(**data, history=history, warm_start=warm)
    for array, snapshot in zip(arrays, snapshots, strict=True):
        np.testing.assert_array_equal(array, snapshot, strict=True)
    new = step.history
    outputs = (step.claimed_slot, step.initial_multiplier, *step[:3], new.valid, new.multiplier)
    for actual, target in zip(outputs, expected, strict=True):
        np.testing.assert_array_equal(actual, target, strict=True)
        assert actual.tobytes() == target.tobytes()
    assert new.timestep == data['timestep']
    for name in ('constraint_id', 'endpoints', 'rest_length', 'compliance'):
        field = getattr(new, name)
        np.testing.assert_array_equal(field, np.broadcast_to(data[name], field.shape), strict=True)
        assert not np.shares_memory(field, data[name])
    data.update(position=step.position, velocity=step.velocity)
    return step, (new, records)


def test_constant_load(dtype):
    data = _reference_case(dtype)
    data['position'][0, 0, 0] = -0.0
    previous = None
    for frame, dt in enumerate([0.5, 0.25, 0.125, 0.5]):
        data['timestep'] = dtype(dt)
        step, previous = _reference_advance(data, previous)
        assert step.claimed_slot.item() == (0 if frame else -1)
        assert step.initial_multiplier.item() == (-dt**2 / 2 if frame else 0)
        assert step.history.multiplier.item() == -dt**2
        assert step.predicted_position[0, 1, 0] == 1.25 + dt**2
        assert step.position[0, 1, 0] == 1.25
        assert not step.velocity.any()


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('rounds', [1, 4])
def test_shared_three_frames(dtype, count, rounds):
    data = _reference_case(dtype, count)
    rows = np.arange(count)
    data['acceleration'][:, 2, 2] = (rows + 1) / 128
    data['valid'][rows % 7 == 4, 3] = False
    data['inv_mass'][rows % 5 == 3, 2] = 0
    previous = None
    for frame, (dt, ids, edges) in enumerate([
        (0.5, [37, 5, 8], [(0, 1), (1, 2), (2, 3)]),
        (0.25, [5, 37, 9, 4], [(2, 1), (0, 1), (2, 3), (0, 2)]),
        (0.5, [8, 4, 5], [(2, 3), (2, 0), (1, 2)]),
    ]):
        shape = (count, len(ids))
        keys = np.tile(ids, (count, 1))
        keys[rows % 3 == 1, 0] += 100
        mask = np.ones(shape, bool)
        mask[rows % 4 == 2, 1] = False
        softness = np.full(shape, 0.125 * (frame + 1), dtype)
        softness[keys == 5] = 0
        softness[~mask] = np.nan
        data.update(timestep=dtype(dt), iterations=rounds, endpoints=np.array(edges), constraint_id=keys,
                    rest_length=np.ones(shape, dtype), compliance=softness, constraint_valid=mask)
        old = previous[0] if previous else None
        cold = pbd_frame_history(**data, history=old)
        step, previous = _reference_advance(data, previous)
        if frame:
            assert (cold.claimed_slot == -1).all() and not cold.initial_multiplier.any()
            assert not np.array_equal(step.position, cold.position)
            assert step.claimed_slot[0].tolist() == ([1, 0, -1, -1] if frame == 1 else [-1, 3, 0])
        if frame == 1:
            # half of the force-preserving (1/4)², over the two claimed rows at node 1
            assert step.initial_multiplier[0, 1] == old.multiplier[0, 0] * dtype(0.03125)


@pytest.mark.parametrize('change', ['id', 'pair', 'rest', 'rigid', 'disabled', 'invalid', 'fixed', 'coincident',
                                    'off', 'zero'])
def test_binding_lifetime(dtype, change):
    data = _reference_case(dtype)
    first, previous = _reference_advance(data)
    assert first.history.multiplier.item() != 0
    if change == 'id':
        data['constraint_id'][0] += 1
    elif change == 'pair':
        data['endpoints'][0, 1] = 2
    elif change == 'rest':
        data['rest_length'].fill(2)
    elif change == 'rigid':
        data['compliance'].fill(0)
    elif change == 'disabled':
        data['constraint_valid'].fill(False)
    elif change == 'invalid':
        data['valid'][0, 0] = False
    elif change == 'fixed':
        data['inv_mass'].fill(0)
    elif change == 'coincident':
        data['position'][0, 1] = 0
        data['acceleration'].fill(0)
    elif change == 'zero':
        data['iterations'] = 0
    second, previous = _reference_advance(data, previous, warm=change != 'off')
    assert second.claimed_slot.item() == -1 and not second.initial_multiplier.any()
    third, _ = _reference_advance(_reference_case(dtype), previous)
    assert third.claimed_slot.item() == (0 if change == 'off' else -1)


def test_empty_gap(dtype):
    _, previous = _reference_advance(_reference_case(dtype))
    data = _reference_case(dtype)
    for name in ('constraint_id', 'endpoints'):
        data[name] = data[name][:0]
    for name in ('rest_length', 'compliance', 'constraint_valid'):
        data[name] = data[name][:, :0]
    empty, previous = _reference_advance(data, previous)
    assert empty.history.multiplier.shape == (1, 0)
    step, _ = _reference_advance(_reference_case(dtype), previous)
    assert step.claimed_slot.item() == -1


@pytest.mark.parametrize('duplicate', [False, True])
def test_parallel_edges(dtype, duplicate):
    data = _reference_case(dtype)
    for name in ('constraint_id', 'endpoints'):
        data[name] = np.repeat(data[name], 2, axis=0)
    for name in ('rest_length', 'compliance', 'constraint_valid'):
        data[name] = np.repeat(data[name], 2, axis=1)
    if duplicate:
        with pytest.raises(ValueError, match='duplicate'):
            pbd_frame_history(**data)
        return
    data['constraint_id'][1] = 91
    data['compliance'][0, 1] = 0.5
    first, previous = _reference_advance(data)
    assert first.history.multiplier[0, 0] != first.history.multiplier[0, 1]
    data['constraint_id'] = data['constraint_id'][::-1]
    data['compliance'] = data['compliance'][:, ::-1]
    data['endpoints'] = data['endpoints'][:, ::-1]
    second, _ = _reference_advance(data, previous)
    assert second.claimed_slot.tolist() == [[1, 0]]
    # Half the force-preserving seed, over the two claimed rows at each node.
    np.testing.assert_array_equal(second.initial_multiplier, first.history.multiplier[:, ::-1] / 4, strict=True)


@pytest.fixture(params=[pytest.param('level1', marks=pytest.mark.simulator),
                        pytest.param('level2', marks=pytest.mark.compiled)])
def launches(request, monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from tests.support import compiled

    records = []
    simulate = _conv.Kernel.simulate_batch
    if request.param == 'level2':
        compiler = compiled.fresh()

    def launch(kernel, *args):
        assert kernel.segment == 'pbd_frame_history' and kernel.sbuf_peak <= _conv.CAPACITY
        if request.param == 'level1':
            result = simulate(kernel, *args)
        else:
            folder = tmp_path / str(len(records))
            folder.mkdir()
            neff, result = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        records.append((args, result))
        return result

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)
    return records


def _kernel_case(count):
    position = np.tile(np.array([[0, 0, 0], [1.25, 0, 0], [2, 1, 0], [3, 1, 1]], np.float32), (count, 1, 1))
    acceleration = np.zeros_like(position)
    acceleration[:, 1, 0] = 1
    return dict(timestep=np.float32(.5), position=position, velocity=np.zeros_like(position), acceleration=acceleration,
                inv_mass=np.tile(np.array([0, 1, 2, .5], np.float32), (count, 1)), valid=np.ones((count, 4), bool),
                rest_length=np.ones((count, 1), np.float32), compliance=np.full((count, 1), .25, np.float32),
                constraint_valid=np.ones((count, 1), bool), endpoints=np.array([[0, 1]], np.int32),
                constraint_id=np.array([37]), iterations=2)


def _exact(actual, expected):
    np.testing.assert_array_equal(actual, expected, strict=True)
    if np.asarray(expected).dtype == np.float32:
        np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))


def _check(actual, expected, data, frames):
    _exact(actual.claimed_slot, expected.claimed_slot)
    for got, want in zip(actual.history[:-1], expected.history[:-1], strict=True):
        _exact(got, want)
    unclaimed = expected.claimed_slot < 0
    _exact(actual.initial_multiplier[unclaimed], expected.initial_multiplier[unclaimed])
    inactive = ~expected.history.valid
    _exact(actual.history.multiplier[inactive], expected.history.multiplier[inactive])
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    for got, want in zip(actual[:3], expected[:3], strict=True):
        _exact(got[fixed], want[fixed])
    for name in ('predicted_position', 'position', 'velocity', 'initial_multiplier', 'multiplier'):
        got, want = (getattr(step.history if name == 'multiplier' else step, name) for step in (actual, expected))
        assert got.dtype == want.dtype == np.float32 and got.shape == want.shape
        bound = np.abs(want.astype(np.float64)) + 1
        if name == 'velocity':
            terms = np.abs(expected.position.astype(np.float64)) + np.abs(data['position'].astype(np.float64))
            bound = frames * (terms / data['timestep'] + 1)
        ratio = np.abs(got.astype(np.float64) - want) / (16 * np.finfo(np.float32).eps * bound)
        assert (ratio <= 1).all(), (name, ratio.max(), got, want)


def _kernel_advance(data, launches, previous=None, warm=True, frames=1):
    from neuron_sim.pbd.scheduling.pbd_frame_history import kernel as pbd_frame_history

    actual_old, expected_old = previous or (None, None)
    inputs = data if frames == 1 else dict(data, position=actual_old.position, velocity=actual_old.velocity)
    start = len(launches)
    actual = pbd_frame_history.pbd_frame_history(**inputs, warm_start=warm,
                                                history=actual_old.history if actual_old else None)
    expected = reference(**data, warm_start=warm, history=expected_old.history if expected_old else None)
    count = len(data['position'])
    assert len(launches) - start == (count + 127) // 128
    for batch, (args, outputs) in enumerate(launches[start:]):
        rows = min(128, count - 128 * batch)
        real = slice(128 * batch, 128 * batch + rows)
        if frames > 1:
            _exact(args[1][:rows, 0], actual_old.position[real])
            _exact(args[2][:rows, 0], actual_old.velocity[real])
        if actual_old and warm and data['iterations'] and actual_old.history.multiplier.size:
            _exact(args[-1][:rows, 0, :, 0], actual_old.history.multiplier[real])
            _exact(args[-2][:rows, 0, :, 0], actual_old.history.valid[real].astype(np.int32))
        if batch and rows < 128:
            for tile, first in zip(outputs, launches[start][1], strict=True):
                _exact(tile[rows:], np.broadcast_to(first[0], tile[rows:].shape))
    _check(actual, expected, data, frames)
    return actual, expected


def test_equilibrium(launches):
    data = _kernel_case(1)
    first = _kernel_advance(data, launches)
    actual, _ = _kernel_advance(data, launches, first)
    assert actual.claimed_slot.item() == 0
    assert abs(actual.initial_multiplier.item() + .125) <= 16 * np.finfo(np.float32).eps   # half the held -0.25


def test_three_frames(launches):
    data = _kernel_case(129)
    rows = np.arange(129)
    data['acceleration'][:, 2, 2] = (rows + 1) / 128
    data['valid'][rows % 7 == 4, 3] = False
    data['inv_mass'][rows % 5 == 3, 2] = 0
    previous = None
    for frame, (step, keys, pairs) in enumerate((
            (.5, [37, 5, 8], [(0, 1), (1, 2), (2, 3)]),
            (.25, [5, 37, 9, 4], [(2, 1), (0, 1), (2, 3), (0, 2)]),
            (.5, [8, 4, 5], [(2, 3), (2, 0), (1, 2)]))):
        ids = np.tile(keys, (129, 1))
        ids[rows % 3 == 1, 0] += 100
        mask = np.ones(ids.shape, bool)
        mask[rows % 4 == 2, 1] = False
        softness = np.full(ids.shape, .125 * (frame + 1), np.float32)
        softness[ids == 5] = 0
        softness[~mask] = np.nan
        data.update(timestep=np.float32(step), endpoints=np.array(pairs), constraint_id=ids,
                    rest_length=np.ones(ids.shape, np.float32), compliance=softness, constraint_valid=mask)
        previous = _kernel_advance(data, launches, previous, frames=frame + 1)
        actual, expected = previous
        assert actual.claimed_slot[0].tolist() == ([-1] * 3, [1, 0, -1, -1], [-1, 3, 0])[frame]
        assert not np.array_equal(actual.position[0], actual.position[-1])
        data.update(position=expected.position, velocity=expected.velocity)


def test_parallel_ids(launches):
    data = _kernel_case(1)
    for key in ('constraint_valid', 'compliance', 'rest_length'):
        data[key] = np.repeat(data[key], 2, axis=1)
    data.update(endpoints=np.array([[0, 1], [0, 1]]), constraint_id=np.array([2**55 + 1, 2**55 + 2]))
    data['compliance'][0, 1] = .5
    first = _kernel_advance(data, launches)
    data.update(endpoints=data['endpoints'][:, ::-1], constraint_id=data['constraint_id'][::-1],
                compliance=data['compliance'][:, ::-1])
    actual, _ = _kernel_advance(data, launches, first)
    assert actual.claimed_slot.tolist() == [[1, 0]]


def test_binding_filters(launches):
    data = _kernel_case(7)
    first = _kernel_advance(data, launches)
    data['constraint_id'] = np.full((7, 1), 37)
    data['constraint_id'][0, 0] += 2**40
    data['rest_length'][1] = np.nextafter(np.float32(1), np.float32(2))
    data['compliance'][2] = 0
    data['constraint_valid'][3] = False
    data['valid'][4, 0] = False
    data['inv_mass'][5] = 0
    data['position'][6, 1] = 0
    data['acceleration'][6] = 0
    actual, _ = _kernel_advance(data, launches, first)
    assert (actual.claimed_slot == -1).all()
    _exact(actual.position[3:], actual.predicted_position[3:])


@pytest.mark.parametrize('mode', ['off', 'zero', 'pair', 'empty'])
def test_history_lifetime(launches, mode):
    first = _kernel_advance(_kernel_case(1), launches)
    data = _kernel_case(1)
    if mode == 'zero':
        data['iterations'] = 0
    elif mode == 'pair':
        data['endpoints'][0, 1] = 2
    elif mode == 'empty':
        for name in ('constraint_valid', 'rest_length', 'compliance'):
            data[name] = data[name][:, :0]
        for name in ('endpoints', 'constraint_id'):
            data[name] = data[name][:0]
    second = _kernel_advance(data, launches, first, warm=mode != 'off')
    assert (second[0].claimed_slot == -1).all()
    if mode in ('zero', 'empty'):
        _exact(second[0].position, second[0].predicted_position)
    third, _ = _kernel_advance(_kernel_case(1), launches, second)
    assert third.claimed_slot.item() == (0 if mode == 'off' else -1)
