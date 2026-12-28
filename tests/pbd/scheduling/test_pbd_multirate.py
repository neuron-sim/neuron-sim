"""Explicit event timelines and scalar determinant-based XPBD replay.

Replay independent float32 and device histories across base steps.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.scheduling.pbd_multirate.reference import RateGroup, RateHistory, pbd_multirate


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_scene(dtype, count=1):
    position = np.tile(np.array([[0, 0, 0], [1.25, 0, 0], [0, 1, 0], [.25, .25, 1]], dtype), (count, 1, 1))
    position[:, 1, 0] += np.arange(count, dtype=dtype) / 1024
    velocity = np.zeros_like(position)
    velocity[:, 2, 0] = .03125
    acceleration = np.zeros_like(position)
    acceleration[:, 3, 2] = -.015625
    mass = np.tile(np.array([0, 1, .5, 1.5], dtype), (count, 1))
    valid = np.ones_like(mass, bool)
    valid[3::5, 3] = False

    def group(nodes, rest, compliance):
        shape = (count, len(nodes))
        return RateGroup(np.array(nodes), np.tile(np.array(rest, dtype), (count, 1)),
                         np.full(shape, compliance, dtype), np.tile(np.arange(len(nodes)), (count, 1)),
                         np.ones(shape, bool))

    edges = group([[0, 1], [1, 2]], [1, 1.5], 2)
    edges.valid[1::3, 0] = False
    volume = group([[0, 2, 1, 3]], [-.125], .5)
    return dict(position=position, velocity=velocity, acceleration=acceleration, inv_mass=mass,
                valid=valid, groups=(edges, volume), iterations=2, timestep=.5)


def _measure(points):
    if len(points) == 2:
        line = points[0] - points[1]
        length = np.linalg.norm(line)
        return length, np.array([line, -line]) / length
    matrix = np.column_stack((np.ones(4), points))
    gradient = np.empty_like(points)
    for row, axis in np.ndindex(points.shape):
        minor = np.delete(np.delete(matrix, row, axis=0), axis + 1, axis=1)
        gradient[row, axis] = (-1)**(row + axis + 1) * np.linalg.det(minor) / 6
    return np.linalg.det(matrix) / 6, gradient


def _reference(data, position, velocity, multipliers, events):
    valid, mass, step = data['valid'], data['inv_mass'], data['timestep']
    moving = valid & (mass > 0)
    predicted = np.where(valid[..., None], position, 0.)
    predicted[moving] += step * (velocity[moving] + step * data['acceleration'][moving].astype(float))
    projected = predicted.copy()
    for index, (interval, prior) in enumerate(events):
        group = data['groups'][index]
        values = multipliers[index]
        if not prior:
            values.fill(0)
        if not interval:
            continue
        if prior:
            values *= (interval / prior)**2
        for env in range(len(position)):
            for _ in range(data['iterations']):
                # Each row's change is scaled by the reciprocal of the largest solved-row count among its nodes, for
                # the multiplier and the motion alike: the plain sum over-shoots a node with several rows, which
                # diverges on a mesh.
                update = np.zeros_like(position[env])
                counts = np.zeros(len(position[env]))
                rows = []
                for slot, nodes in enumerate(group.endpoints):
                    if not group.valid[env, slot] or not valid[env, nodes].all():
                        continue
                    measure, gradient = _measure(projected[env, nodes])
                    weight = mass[env, nodes].astype(float)
                    response = weight @ (gradient**2).sum(axis=1)
                    counts[nodes] += response > 0
                    rows.append((slot, nodes, measure, gradient, weight, response))
                for slot, nodes, measure, gradient, weight, response in rows:
                    alpha = float(group.compliance[env, slot]) / interval**2
                    change = (group.rest[env, slot] - measure - alpha * values[env, slot]) / (response + alpha)
                    change /= max(counts[nodes].max(), 1)
                    values[env, slot] += change
                    update[nodes] += change * weight[:, None] * gradient
                projected[env] += update
    recovered = np.zeros_like(position)
    recovered[moving] = (projected[moving] - position[moving]) / step
    return predicted, projected, recovered


def _reference_check(actual, expected, dtype):
    assert actual.dtype == dtype
    ratio = np.max(abs(actual.astype(float) - expected) / (1 + abs(expected))) / (16 * np.finfo(dtype).eps)
    assert ratio <= 1, ratio
    return ratio


_FAST = [(.5, 0), (1, .5), (.5, 1), (.5, .5)]
_SLOW = [(.5, 0), (0, .5), (1.5, .5), (0, 1.5)]
_OFFSET = [(0, 0), (1.5, 0), (0, 1.5), (1, 1.5)]


@pytest.mark.parametrize('count', [1, 129])
@pytest.mark.parametrize('schedule,table', [
    (((1, 0), (1, 0)), (_FAST, _FAST)),
    (((1, 0), (2, 0)), (_FAST, _SLOW)),
    (((2, 1), (2, 0)), (_OFFSET, _SLOW)),
    (((3, 0), (2, 1)), ([(.5, 0), (0, .5), (0, .5), (2, .5)], _OFFSET)),
], ids=['equal', 'slow', 'offset', 'coincide'])
def test_event_replay(dtype, count, schedule, table):
    data = _reference_scene(dtype, count)
    groups = tuple(group._replace(period=period, phase=phase)
                   for group, (period, phase) in zip(data['groups'], schedule, strict=True))
    data['groups'] = groups
    position, velocity = data['position'].astype(float), data['velocity'].astype(float)
    values = [np.zeros(group.rest.shape) for group in groups]
    previous = None
    ratios = []
    for step, events in zip((.5, 1., .5, .5), zip(*table, strict=True), strict=True):
        data['timestep'] = step
        predicted, position, velocity = _reference(data, position, velocity, values, events)
        result = pbd_multirate(**data, previous=previous)
        np.testing.assert_array_equal(result.active, [bool(event[0]) for event in events], strict=True)
        for actual, expected in zip(result[:3], (predicted, position, velocity), strict=True):
            ratios.append(_reference_check(actual, expected, dtype))
        fixed = ~data['valid'] | (data['inv_mass'] == 0)
        np.testing.assert_array_equal(result.position[fixed], position[fixed])
        np.testing.assert_array_equal(result.velocity[fixed], 0)
        for index, state in enumerate(result.history):
            ratios.append(_reference_check(state.multiplier, values[index], dtype))
            if previous and not result.active[index]:
                np.testing.assert_array_equal(state.multiplier, previous[index].multiplier)
                np.testing.assert_array_equal(state.scale, previous[index].scale)
        data.update(position=result.position, velocity=result.velocity)
        previous = result.history


@pytest.mark.parametrize('control', ['reset', 'disable'])
def test_restart(dtype, control):
    data = _reference_scene(dtype)
    edges, volume = data['groups']
    slow = volume._replace(period=3, phase=1)
    previous = None
    position, velocity = data['position'].astype(float), data['velocity'].astype(float)
    values = [np.zeros(group.rest.shape) for group in data['groups']]
    events = [(0, 0), (1, 0), (0, 0), (0, 0), (1, 0)] if control == 'disable' else [(0, 0), (1, 0), (0, 0), (1, 0)]
    for tick, event in enumerate(events):
        group = slow._replace(reset=control == 'reset' and tick == 2, enabled=control != 'disable' or tick != 2)
        data['groups'] = (edges, group)
        predicted, position, velocity = _reference(data, position, velocity, values,
                                                   [(.5, .5 if tick else 0), event])
        result = pbd_multirate(**data, previous=previous)
        np.testing.assert_array_equal(result.active, [True, bool(event[0])])
        for actual, expected in zip(result[:3], (predicted, position, velocity), strict=True):
            _reference_check(actual, expected, dtype)
        for state, expected in zip(result.history, values, strict=True):
            _reference_check(state.multiplier, expected, dtype)
        previous = result.history
        data.update(position=result.position, velocity=result.velocity)


def test_disable_due_group(dtype):
    data = _reference_scene(dtype)
    first = pbd_multirate(**data)
    data.update(position=first.position, velocity=first.velocity,
                groups=tuple(group._replace(enabled=False) for group in data['groups']))
    result = pbd_multirate(**data, previous=first.history)
    np.testing.assert_array_equal(result.active, [False, False])
    np.testing.assert_array_equal(result.position, result.predicted_position)
    for state in result.history:
        np.testing.assert_array_equal(state.multiplier, 0)
        np.testing.assert_array_equal(state.constraint_id, -1)


def test_rebind_during_idle(dtype):
    data = _reference_scene(dtype, 7)
    edges = data['groups'][0]._replace(period=4)
    data['groups'] = (edges,)
    first = pbd_multirate(**data)
    original = first.history[0].multiplier.copy()
    assert original[0].all()
    moved = RateGroup(edges.endpoints[::-1], edges.rest[:, ::-1], edges.compliance[:, ::-1],
                      edges.constraint_id[:, ::-1], edges.valid[:, ::-1], period=4)
    moved.constraint_id[0, 0] = 42
    moved.valid[2, 0] = False
    moved.rest[3, 1] = 2
    moved.compliance[4, 0] = 0
    data.update(groups=(moved,), position=first.position, velocity=first.velocity)
    second = pbd_multirate(**data, previous=first.history)
    expected = original[:, ::-1].copy()
    expected[[0, 2, 3, 4], [0, 0, 1, 0]] = 0
    np.testing.assert_array_equal(second.history[0].multiplier, expected)
    np.testing.assert_array_equal(first.history[0].multiplier, original)
    moved.valid[2, 0] = True
    moved.constraint_id[0, 0] = 1
    moved.endpoints[1] = [0, 2]
    third = pbd_multirate(**data, previous=second.history)
    expected[:, 1] = 0
    np.testing.assert_array_equal(third.history[0].multiplier, expected)


def test_rigid_and_compliant_rescale(dtype):
    data = _reference_scene(dtype)
    edges = data['groups'][0]
    edges.compliance[0, 0] = 0
    data.update(groups=(edges,), iterations=1)
    first = pbd_multirate(**data)
    edges.compliance[0, 1] *= 2
    data.update(timestep=1., iterations=0, position=first.position, velocity=first.velocity)
    second = pbd_multirate(**data, previous=first.history)
    np.testing.assert_array_equal(second.history[0].multiplier, first.history[0].multiplier * [[4, 2]])
    np.testing.assert_array_equal(second.position, second.predicted_position)


def test_no_response(dtype):
    data = _reference_scene(dtype, 2)
    data['position'][0] = 0
    data['velocity'].fill(0)
    data['acceleration'].fill(0)
    data['inv_mass'][1] = 0
    result = pbd_multirate(**data)
    np.testing.assert_array_equal(result.position, data['position'])
    np.testing.assert_array_equal(result.velocity, 0)
    for state in result.history:
        np.testing.assert_array_equal(state.multiplier, 0)


def test_empty_groups(dtype):
    data = _reference_scene(dtype)
    data['groups'] = ()
    result = pbd_multirate(**data)
    assert not result.history and not result.active.size
    np.testing.assert_array_equal(result.position, result.predicted_position)
    np.testing.assert_array_equal(result.velocity, data['velocity'] + .5 * data['acceleration'])


@pytest.mark.parametrize('changes', [dict(period=0), dict(period=True), dict(phase=-1), dict(phase=1),
                                     dict(constraint_id=np.array([[1, 1]])),
                                     dict(endpoints=np.array([[0, 4], [1, 2]]))])
def test_invalid_group(changes):
    data = _reference_scene(np.float64)
    data['groups'] = (data['groups'][0]._replace(**changes),)
    with pytest.raises(ValueError):
        pbd_multirate(**data)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    if request.param == 'nki':
        return lambda kernel, args: kernel.simulate_batch(*args)
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    from tests.support.compiled import namespace

    compile_trn2 = namespace()['compile_trn2']

    def compiled(kernel, args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0 and outputs is not None
        assert (folder / 'sg00/instruction_stats.txt').stat().st_size
        return outputs

    return compiled


def _kernel_scene(count):
    rng = np.random.default_rng(147)
    position = np.tile(np.array([[0, 0, 0], [1.2, .1, 0], [0, 1, .1], [.2, .1, 1.1]], np.float32), (count, 1, 1))
    position += rng.uniform(-.04, .04, position.shape).astype(np.float32)
    velocity = rng.uniform(-.05, .05, position.shape).astype(np.float32)
    acceleration = rng.uniform(-.03, .03, position.shape).astype(np.float32)
    mass = np.tile(np.array([0, 1, .5, 1.5], np.float32), (count, 1))
    valid = np.ones_like(mass, bool)
    valid[4::7, 3] = False

    def group(nodes, rest, compliance):
        shape = (count, len(nodes))
        ids = np.tile(np.arange(len(nodes), dtype=np.int32) + 2**24, (count, 1))
        return RateGroup(np.array(nodes, np.int32), np.tile(np.array(rest, np.float32), (count, 1)),
                         np.full(shape, compliance, np.float32), ids, np.ones(shape, bool))

    edges = group([[0, 1], [1, 2]], [.9, 1.35], .75)
    volume = group([[0, 2, 1, 3]], [-.12], .25)
    edges.valid[2::5, 0] = False
    return position, velocity, acceleration, mass, valid, (edges, volume)


def _rows(count, values):
    return np.broadcast_to(values, (count, len(values))).copy()


def _history(count, history):
    if not history:
        return {}
    rows = np.concatenate([np.pad(item.endpoints, ((0, 0), (0, 4 - item.endpoints.shape[1])),
                                  constant_values=-1) for item in history])
    return dict(tick=_rows(count, [item.tick for item in history]).astype(np.int32),
                elapsed=_rows(count, [item.elapsed for item in history]),
                endpoints=np.broadcast_to(rows, (count, *rows.shape)),
                **{out: np.concatenate([getattr(item, key) for item in history], axis=1)
                   for out, key in [('bound_id', 'constraint_id'), ('bound_rest', 'rest'),
                                    ('scale', 'scale'), ('multiplier', 'multiplier')]})


def _inputs(step, position, velocity, acceleration, mass, valid, groups, previous):
    from neuron_sim.pbd.scheduling.pbd_multirate.kernel import BINDING

    count = len(position)
    data = SimpleNamespace(nenv=count, position=position, velocity=velocity, acceleration=acceleration,
                           inv_mass=mass, valid=valid, timestep=np.full((count, 1), step, np.float32))
    for key in ('period', 'phase', 'enabled', 'reset'):
        setattr(data, key, _rows(count, [getattr(group, key) for group in groups]))
    for key in ('rest', 'compliance', 'constraint_id', 'valid'):
        values = np.concatenate([getattr(group, key) for group in groups], axis=1)
        setattr(data, 'slot_valid' if key == 'valid' else key, values)
    for name in BINDING.reads:
        if name.startswith('old_'):
            key = name.removeprefix('old_')
            setattr(data, name, previous['bound_' + key if key in ('rest', 'id') else key])
    return data


def _run(launch, kernel, data, tail):
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        outputs = launch(kernel, args)
        if tail and index == 1:
            alternate = tuple(arg.copy() for arg in args)
            for arg, name in zip(alternate, kernel.reads, strict=True):
                arg[1:, 0] = getattr(data, name)[1:128].reshape(arg[1:, 0].shape)
            other = launch(kernel, alternate)
            for left, right in zip(outputs, other, strict=True):
                np.testing.assert_array_equal(left[0].view(np.uint32), right[0].view(np.uint32))
        batches.append(outputs)
    result = {}
    for key, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        tile = np.concatenate(parts)[:data.nenv, 0]
        result[key] = tile[..., 0] if tile.shape[-1] == 1 else tile
    return result


def _kernel_check(actual, reference, data, step):
    from neuron_sim.pbd.scheduling.pbd_multirate.kernel import BINDING

    expected = _history(data.nenv, reference.history)
    expected.update(predicted_position=reference.predicted_position, projected_position=reference.position,
                    recovered_velocity=reference.velocity, active=_rows(data.nenv, reference.active).astype(np.int32))
    for key, value in actual.items():
        target = expected[key]
        assert value.shape == target.shape and value.dtype == target.dtype, key
        if target.dtype == np.int32 or key in ('bound_rest', 'elapsed'):
            np.testing.assert_array_equal(value, target, err_msg=key)
            continue
        assert np.isfinite(value).all(), key
        ratio = abs(value.astype(float) - target) / ((1 + abs(target.astype(float))) * (16 * np.finfo(np.float32).eps))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (key, worst, value[worst], target[worst])
        if key in BINDING.writes[:3]:
            fixed = ~data.valid | (data.inv_mass == 0)
            np.testing.assert_array_equal(value[fixed], target[fixed])
        if key in ('multiplier', 'scale'):
            np.testing.assert_array_equal(value[target == 0], target[target == 0])


CASES = [
    ('equal', 1, 2, 2), ('different', 7, 1, 3), ('offset', 7, 1, 3), ('two_frames', 7, 2, 4),
    ('tail', 129, 1, 2), ('phase_switch', 7, 1, 3), ('disable', 7, 1, 3), ('reset', 7, 1, 2),
    ('identity', 7, 1, 2), ('reorder', 7, 1, 2), ('rigid', 7, 1, 2), ('zero_rounds', 7, 0, 2),
    ('degenerate', 7, 1, 1), ('fixed', 7, 1, 1), ('large_tick', 7, 1, 2), ('invalid', 7, 1, 2),
]


@pytest.mark.parametrize('case,count,iterations,steps', CASES, ids=[item[0] for item in CASES])
@pytest.mark.simulator
def test_replay(launch, case, count, iterations, steps):
    from neuron_sim.pbd.scheduling.pbd_multirate.kernel import BINDING, build

    position, velocity, acceleration, mass, valid, groups = _kernel_scene(count)
    edges, volume = groups
    if case == 'degenerate':
        position.fill(0)
        velocity.fill(0)
        acceleration.fill(0)
    if case == 'fixed':
        mass.fill(0)
    if case == 'rigid':
        edges.compliance[:, 0] = 0
    if case == 'invalid':
        edges.rest[~edges.valid] = np.nan
        edges.compliance[~edges.valid] = np.nan
        mass[~valid] = np.nan
        acceleration[~valid] = np.nan
    if case in ('different', 'two_frames', 'tail'):
        volume = volume._replace(period=2)
    if case == 'offset':
        edges, volume = edges._replace(period=2), volume._replace(period=2, phase=1)
    if case in ('phase_switch', 'identity', 'reorder', 'invalid'):
        edges = edges._replace(period=3)
    if case == 'large_tick':
        edges, volume = edges._replace(period=3, phase=2), volume._replace(period=7, phase=1)
    groups = edges, volume
    initial = []
    for group in groups:
        warm = case in ('zero_rounds', 'large_tick')
        values = np.full_like(group.rest, .125 if warm else 0.)
        initial.append(RateHistory(2**24 + 1 if case == 'large_tick' else 0, np.float32(0), group.endpoints,
                                   group.constraint_id if warm else np.full_like(group.constraint_id, -1),
                                   group.rest.copy(), values * 8, values))
    history = tuple(initial) if warm else None
    previous = _history(count, initial)
    device_position, device_velocity = position, velocity
    kernel = build([group.endpoints for group in groups], 4, iterations)
    assert kernel.sbuf_peak <= 212984
    for step in range(steps):
        if case == 'phase_switch':
            edges = edges._replace(period=(3, 2, 4)[step], phase=(0, 1, 0)[step])
        if case == 'disable':
            edges = edges._replace(enabled=step != 1)
        if case == 'reset':
            volume = volume._replace(reset=step == 1)
        if step == 1 and case == 'identity':
            edges.constraint_id[0] = (2**24 + 5, 2**24)
            edges.rest[1, 1] += .1
            edges.compliance[2, 1] = 0
            edges.valid[3, 1] = False
            valid[4, 2] = False
            edges.compliance[5, 1] *= 2
            edges = edges._replace(endpoints=np.array([[1, 0], [1, 2]], np.int32))
            kernel = build([edges.endpoints, volume.endpoints], 4, iterations)
        if step == 1 and case == 'reorder':
            edges = edges._replace(endpoints=edges.endpoints[::-1], constraint_id=edges.constraint_id[:, ::-1],
                                   rest=edges.rest[:, ::-1], compliance=edges.compliance[:, ::-1],
                                   valid=edges.valid[:, ::-1])
            kernel = build([edges.endpoints, volume.endpoints], 4, iterations)
        if step == 1 and case == 'zero_rounds':
            edges.compliance[:, 1] *= 2
        groups = edges, volume
        dt = np.float32((.5, .75, .5, .625)[step])
        data = _inputs(dt, device_position, device_velocity, acceleration, mass, valid, groups, previous)
        actual = _run(launch, kernel, data, case == 'tail' and step == 0)
        assert tuple(actual) == BINDING.writes
        reference = pbd_multirate(dt, position, velocity, acceleration, mass, valid, groups, iterations, history)
        _kernel_check(actual, reference, data, step)
        if case in ('different', 'two_frames', 'tail', 'offset', 'phase_switch', 'reorder', 'invalid'):
            for index, section in enumerate((slice(0, 2), slice(2, 3))):
                if not reference.active[index]:
                    for name in ('scale', 'multiplier'):
                        prior = previous[name][:, section]
                        if case == 'reorder' and index == 0:
                            prior = prior[:, ::-1]
                        np.testing.assert_array_equal(actual[name][:, section].view(np.uint32), prior.view(np.uint32))
        previous = actual
        device_position, device_velocity = actual['projected_position'], actual['recovered_velocity']
        position, velocity, history = reference.position, reference.velocity, reference.history


@pytest.mark.parametrize('clock', [False, True])
@pytest.mark.simulator
def test_empty(launch, clock):
    from neuron_sim.pbd.scheduling.pbd_multirate.kernel import BINDING, build

    position, velocity, acceleration, mass, valid, _ = _kernel_scene(7)
    empty = np.empty((7, 0), np.float32)
    group = RateGroup(np.empty((0, 2), np.int32), empty, empty, empty.astype(np.int32), empty.astype(bool))
    groups = (group,) if clock else ()
    kernel = build([item.endpoints for item in groups], 4)
    data = SimpleNamespace(nenv=7, timestep=np.full((7, 1), .5, np.float32), position=position, velocity=velocity,
                           acceleration=acceleration, inv_mass=mass, valid=valid)
    for name in kernel.reads[6:]:
        setattr(data, name, np.full((7, 1), int(name in ('period', 'enabled')), np.int32))
    actual = _run(launch, kernel, data, False)
    assert tuple(actual) == BINDING.writes[:6 if clock else 3]
    reference = pbd_multirate(.5, position, velocity, acceleration, mass, valid, groups, 1)
    _kernel_check(actual, reference, data, 0)
    np.testing.assert_array_equal(actual['projected_position'], actual['predicted_position'])
