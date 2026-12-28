"""PBD batch state: independent batch histories replayed through both device execution paths, and
independent identity maps and collinear distance solutions of the reference.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.core.pbd_batch_state import reference as numpy_ref
from neuron_sim.pbd.core.pbd_batch_state.reference import Binding, advance, initialize, migrate, reset
from tests.support import compiled


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path):
    if request.param == 'trn2':
        tools = compiled.namespace()

    def run(kernel, *args):
        assert kernel.sbuf_peak <= 212984
        if request.param == 'nki':
            outputs = kernel.simulate_batch(*args)
        else:
            folder = tmp_path / str(len(list(tmp_path.iterdir())))
            folder.mkdir()
            neff, outputs = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
            counts = tools['instruction_counts'](folder)
            assert sum(counts.values()) > 0
        for name, value in zip(kernel.writes, outputs, strict=True):
            if name in ('retained_valid', 'history_valid', 'invalid_timestep'):
                assert value.dtype == np.int32 and np.isin(value, (0, 1)).all()
        return outputs

    return run


def _binding():
    return numpy_ref.Binding(np.array([3, 3 + 2**40, 2**31 + 9, 15]),
                             np.array([[0, 0, 0], [1.25, .25, 0], [2.5, .125, .25], [4, 0, 0]], np.float32),
                             np.array([[3, 4, 5], [.125, 0, 0], [0, -.125, 0], [7, 8, 9]], np.float32),
                             np.array([0, 1, .5, 0], np.float32), np.array([5, 5 + 2**42, 91]),
                             np.array([[0, 1], [1, 2], [2, 3]]), np.array([1, .875, 1.25], np.float32),
                             np.array([.25, .125, .5], np.float32))


def _change(base, case):
    if case == 'reorder':
        nodes, edges = [2, 0, 3, 1], [2, 0, 1]
        return numpy_ref.Binding(base.node_id[nodes], base.position[nodes], base.velocity[nodes], base.inv_mass[nodes],
                                 base.constraint_id[edges], np.array([[2, 0], [3, 1], [0, 3]]),
                                 base.rest_length[edges], base.compliance[edges])
    if case == 'delete':
        return numpy_ref.Binding(base.node_id[:3], base.position[:3], base.velocity[:3], base.inv_mass[:3],
                                 base.constraint_id[:2], base.endpoints[:2], base.rest_length[:2], base.compliance[:2])
    if case == 'anchors':
        return replace(base, inv_mass=np.array([1, 0, 0, 1], np.float32), position=base.position + .25)
    if case == 'material':
        return replace(base, compliance=np.array([.25, .25, .5], np.float32),
                       rest_length=np.array([1, .875, 1], np.float32))
    if case == 'rewire':
        return replace(base, endpoints=np.array([[1, 0], [0, 2], [2, 3]]))
    if case == 'identity':
        return replace(base, node_id=base.node_id + [0, 0, 0, 2**34],
                       constraint_id=base.constraint_id + [2**35, 0, 0])
    if case == 'parallel':
        return replace(base, constraint_id=base.constraint_id[[1, 0, 2]])
    if case == 'coincident':
        return replace(base, position=base.position[[0, 0, 2, 3]], velocity=base.velocity * 0)
    return base


def _check(name, actual, expected, exact):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
    assert actual[exact].tobytes() == expected[exact].tobytes(), name
    target = expected.astype(np.float64)
    error = np.abs(actual - target)
    ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(target)))
    assert ratio.max() <= 1, name


def _state(actual, expected):
    fixed = expected.binding.inv_mass == 0
    for name in ('position', 'velocity'):
        _check(name, getattr(actual, name), getattr(expected, name), (slice(None), fixed))
    _check('multiplier', actual.multiplier, expected.multiplier, ~expected.history_valid)
    for name in ('history_valid', 'timestep'):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize(('case', 'count'), [
    ('reorder', 7), ('delete', 7), ('anchors', 1), ('material', 7), ('rewire', 7),
    ('identity', 7), ('tail', 129), ('disable', 7), ('coincident', 7), ('hold', 7), ('cold', 1), ('parallel', 7),
])
def test_frames(launch, case, count):
    from neuron_sim.pbd.core.pbd_batch_state import kernel as device

    base = _binding()
    if case == 'parallel':
        base = replace(base, endpoints=np.array([[0, 1], [1, 0], [2, 3]]),
                       rest_length=base.rest_length[[0, 0, 2]], compliance=base.compliance[[0, 0, 2]])
    actual = numpy_ref.initialize(base, count)
    rows = np.arange(count)
    actual.position[:, 1, 0] += (rows + 1) / 1024
    actual.velocity[:, 2, 2] -= (rows + 1) / 2048
    if case == 'coincident':
        actual.position[:, 1] = actual.position[:, 0]
        actual.velocity[:, 1] = 0
    if case != 'cold':
        actual.history_valid[:] = True
        actual.history_valid[1::3, 0] = False
        actual.multiplier[:] = -(rows[:, None] + np.array([1, 3, 7])) / 4096
        actual.timestep[:] = .5
    expected = numpy_ref.BatchState(base, *(value.copy() for value in actual[1:]))
    shared = device.build(base, base, 2)
    for index, step in enumerate((.5, .75, .5) if case in ('delete', 'disable') else (.5, .75)):
        target = _change(base, case) if index == 1 else base
        iterations = 0 if case == 'cold' and index else 2
        kernel = shared if case in ('identity', 'tail', 'disable', 'hold', 'parallel') else None
        reset = (rows + index) % 3 == 1 if case in ('identity', 'tail') else np.zeros(count, bool)
        if case == 'coincident' and index:
            reset[:] = True
        commit = rows % 2 == 0 if case == 'hold' and index else np.ones(count, bool)
        enabled = np.ones((count, len(target.constraint_id)), bool)
        if case == 'disable' and index == 1:
            enabled[::2, 1] = False
        acceleration = np.zeros((count, len(target.node_id), 3), np.float32)
        acceleration[:, 2, 1] = (rows + 1) / 2048
        before = numpy_ref.reset(numpy_ref.migrate(expected, target), reset)
        trial = numpy_ref.advance(before, step, acceleration, iterations, constraint_valid=enabled)
        expected = trial.state
        for updated, original in zip(expected[1:], before[1:], strict=True):
            updated[~commit] = original[~commit]
        snapshot = tuple(value.copy() for value in actual[1:])
        result = device.advance(actual, step, acceleration, iterations, binding=target, reset=reset, commit=commit,
                                constraint_valid=enabled, kernel=kernel, launch=launch)
        for value, saved in zip(actual[1:], snapshot, strict=True):
            np.testing.assert_array_equal(value, saved, strict=True)
        _state(result.migrated, before)
        same_input = numpy_ref.reset(numpy_ref.migrate(actual, target), reset)
        for copied, original in zip(result.migrated[1:], same_input[1:], strict=True):
            assert copied.tobytes() == original.tobytes()
        _state(result.state, expected)
        np.testing.assert_array_equal(result.claimed_slot, trial.claimed_slot, strict=True)
        _check('initial', result.initial_multiplier, trial.initial_multiplier, trial.claimed_slot < 0)
        _check('prediction', result.predicted_position, trial.predicted_position,
               (slice(None), target.inv_mass == 0))
        for updated, original in zip(result.state[1:], result.migrated[1:], strict=True):
            assert updated[~commit].tobytes() == original[~commit].tobytes()
        actual = result.state


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


@pytest.fixture(params=[1, 7, 129])
def count(request):
    return request.param


def _reference_binding(dtype):
    return Binding(np.array([93, 11, 67, 21]), np.array([[0, 0, 0], [1.5, 0, 0], [3, 0, 0], [5, 0, 0]], dtype),
                   np.array([[8, 2, 1], [.125, 0, 0], [-.25, 0, 0], [9, 3, 1]], dtype),
                   np.array([0, 1, 1, 0], dtype), np.array([51, 12, 80]), np.array([[0, 1], [1, 2], [2, 3]]),
                   np.array([1, 1, 1.25], dtype), np.array([.25, .5, .25], dtype))


def _shuffle(binding):
    nodes = [2, 0, 3, 1]
    edges = [2, 0, 1]
    return Binding(binding.node_id[nodes], binding.position[nodes], binding.velocity[nodes], binding.inv_mass[nodes],
                   binding.constraint_id[edges], np.array([[2, 0], [1, 3], [0, 3]]),
                   binding.rest_length[edges], binding.compliance[edges])


def _seed(binding, count):
    state = initialize(binding, count)
    rows = np.arange(count)[:, None]
    state.position[:, 1:3, 0] += (rows + 1) / 1024
    state.velocity[:, 1:3, 0] -= (rows + 1) / 2048
    state.multiplier[:] = -(rows + np.array([1, 3, 5])) / 1024
    state.history_valid[:] = True
    state.timestep[:] = .25
    return state


def _snapshot(state):
    return tuple(value.copy() for value in state[1:])


def _exact(actual, expected):
    np.testing.assert_array_equal(actual, expected, strict=True)


def _check_map(source, target):
    before, after = source.binding, target.binding
    for env in range(len(source.position)):
        particles = {int(key): (source.position[env, slot], source.velocity[env, slot])
                     for slot, key in enumerate(before.node_id)}
        for slot, key in enumerate(after.node_id):
            point, speed = particles.get(key, (after.position[slot], after.velocity[slot]))
            if not after.inv_mass[slot]:
                point, speed = after.position[slot], np.zeros(3, point.dtype)
            _exact(target.position[env, slot], point)
            _exact(target.velocity[env, slot], speed)
        for slot, key in enumerate(after.constraint_id):
            matched = False
            for old in np.flatnonzero(before.constraint_id == key):
                matched = (set(before.node_id[before.endpoints[old]]) == set(after.node_id[after.endpoints[slot]])
                           and before.compliance[old] == after.compliance[slot]
                           and before.rest_length[old] == after.rest_length[slot]
                           and after.inv_mass[after.endpoints[slot]].sum() > 0 and source.history_valid[env, old])
                if matched:
                    assert target.multiplier[env, slot] == source.multiplier[env, old]
            assert target.history_valid[env, slot] == matched
            if not matched:
                assert target.multiplier[env, slot] == 0
    _exact(target.timestep, source.timestep)
    for left, right in zip(source[1:], target[1:], strict=True):
        assert not np.shares_memory(left, right)


@pytest.mark.parametrize('change', ['shuffle', 'rewire', 'replace_node', 'replace_edge', 'material', 'anchors'])
def test_identity(dtype, count, change):
    binding = _reference_binding(dtype)
    source = _seed(binding, count)
    source.history_valid[1::3, 0] = False
    saved = _snapshot(source)
    new = _shuffle(binding)
    if change == 'rewire':
        new = replace(new, endpoints=np.array([[2, 0], [1, 0], [0, 3]]))
    elif change == 'replace_node':
        new = replace(binding, node_id=np.array([93, 111, 67, 21]))
    elif change == 'replace_edge':
        new = replace(new, constraint_id=np.array([80, 71, 12]))
    elif change == 'material':
        new = replace(new, compliance=np.array([0, .25, .125], dtype), rest_length=np.array([1.25, 2, 1], dtype))
    elif change == 'anchors':
        new = replace(new, inv_mass=np.array([0, 0, 0, 1], dtype), position=new.position + dtype(.5))
    _check_map(source, migrate(source, new))
    for value, original in zip(source[1:], saved, strict=True):
        _exact(value, original)


def test_delete_and_reintroduce(dtype, count):
    binding = _reference_binding(dtype)
    source = _seed(binding, count)
    reduced = Binding(binding.node_id[:2], binding.position[:2], binding.velocity[:2], binding.inv_mass[:2],
                      binding.constraint_id[:1], binding.endpoints[:1], binding.rest_length[:1], binding.compliance[:1])
    small = migrate(source, reduced)
    _check_map(source, small)
    restored = migrate(small, binding)
    _check_map(small, restored)
    assert not restored.history_valid[:, 1:].any()


def test_empty_constraints(dtype, count):
    binding = _reference_binding(dtype)
    empty = replace(binding, constraint_id=binding.constraint_id[:0], endpoints=binding.endpoints[:0],
                    rest_length=binding.rest_length[:0], compliance=binding.compliance[:0])
    state = migrate(_seed(binding, count), empty)
    step = advance(state, .5, np.zeros_like(state.velocity), 2)
    _exact(step.state.position, state.position + dtype(.5) * state.velocity)
    _exact(step.state.velocity, state.velocity)
    assert step.state.multiplier.shape == (count, 0)
    restored = migrate(step.state, binding)
    assert not restored.history_valid.any()
    assert not restored.multiplier.any()


@pytest.mark.parametrize('selection', ['none', 'part', 'all'])
def test_reset(dtype, count, selection):
    binding = _reference_binding(dtype)
    source = _seed(binding, count)
    source.position[:, [0, 3]] += 4
    source.velocity[:, [0, 3]] = 7
    saved = _snapshot(source)
    mask = np.arange(count) % 3 == 0 if selection == 'part' else np.full(count, selection == 'all')
    restored = reset(source, mask)
    assert restored.binding is binding
    for old, new, original in zip(source[1:], restored[1:], saved, strict=True):
        _exact(old, original)
        _exact(new[~mask], original[~mask])
        assert not np.shares_memory(old, new)
    velocity = binding.velocity.copy()
    velocity[[0, 3]] = 0
    for env in np.flatnonzero(mask):
        _exact(restored.position[env], binding.position)
        _exact(restored.velocity[env], velocity)
    for field in restored[3:]:
        assert not field[mask].any()


def _line_step(binding, points, speeds, load, duration, seed):
    weights = binding.inv_mass.astype(float)
    free = points + np.where(weights > 0, duration * (speeds + duration * load), 0)
    result = free.copy()
    force = seed / duration**2
    for row in range(len(points)):
        for sweep in range(3):
            for slot, (left, right) in enumerate(binding.endpoints):
                gap = result[row, right] - result[row, left]
                assert gap != 0
                if sweep == 0:
                    impulse = seed[row, slot]
                else:
                    soft = float(binding.compliance[slot])
                    error = abs(gap) - float(binding.rest_length[slot]) + soft * force[row, slot]
                    delta = -error / (soft + duration**2 * (weights[left] + weights[right]))
                    force[row, slot] += delta
                    impulse = delta * duration**2
                result[row, left] -= np.sign(gap) * weights[left] * impulse
                result[row, right] += np.sign(gap) * weights[right] * impulse
    return free, result, (result - points) / duration, force * duration**2


def _numeric(actual, expected, dtype):
    assert actual.dtype == dtype
    ratio = np.abs(actual.astype(float) - expected) / ((np.abs(expected) + 1) * 16 * np.finfo(dtype).eps)
    assert ratio.max() <= 1, ratio.max()


@pytest.mark.parametrize('durations', [(.5, 1.), (.5, .25)])
@pytest.mark.parametrize('rewire', [False, True])
def test_two_frames(dtype, count, durations, rewire):
    old = _reference_binding(dtype)
    binding = _shuffle(old)
    if rewire:
        binding = replace(binding, endpoints=np.array([[2, 0], [1, 0], [0, 3]]))
    source = _seed(old, count)
    mask = np.arange(count) % 3 == 1
    state = reset(migrate(source, binding), mask)
    order = [2, 0, 3, 1]
    points = source.position[:, order, 0].astype(float)
    speeds = source.velocity[:, order, 0].astype(float)
    points[mask] = binding.position[:, 0]
    speeds[mask] = np.where(binding.inv_mass, binding.velocity[:, 0], 0)
    force = source.multiplier[:, [2, 0, 1]].astype(float) / .25**2
    if rewire:
        force[:, 1] = 0
    force[mask] = 0
    load = np.zeros_like(source.position)
    load[:, :, 0] = np.arange(count)[:, None] / 1024 - .0625
    for frame, duration in enumerate(durations):
        slots = np.tile(np.arange(3, dtype=np.intp), (count, 1))
        if not frame:
            slots[mask] = -1
            if rewire:
                slots[:, 1] = -1
        # Half the force-preserving seed (see pbd_frame_history), over the most claimed rows at a movable node.
        hits = np.zeros((count, len(binding.inv_mass)))
        for slot, pair in enumerate(binding.endpoints):
            hits[:, pair] += (slots[:, slot] >= 0)[:, None]
        hits[:, binding.inv_mass == 0] = 0
        seed = force * duration**2 / 2 / np.maximum(hits[:, binding.endpoints].max(axis=-1), 1)
        free, points, speeds, multiplier = _line_step(binding, points, speeds, load[:, :, 0], duration, seed)
        result = advance(state, duration, load, 2)
        state = result.state
        _exact(result.claimed_slot, slots)
        assert not result.initial_multiplier[slots < 0].any()
        _exact(state.history_valid, np.ones((count, 3), bool))
        _exact(state.timestep, np.full(count, duration, dtype))
        _numeric(result.initial_multiplier, seed, dtype)
        _numeric(state.multiplier, multiplier, dtype)
        for actual, expected in ((result.predicted_position, free), (state.position, points), (state.velocity, speeds)):
            _numeric(actual[:, :, 0], expected, dtype)
            assert not actual[:, :, 1:].any()
            _exact(actual[:, 1:3, 0], expected[:, 1:3].astype(dtype))
        force = multiplier / duration**2


def test_disabled_and_zero_sweeps(dtype, count):
    state = _seed(_reference_binding(dtype), count)
    load = np.zeros_like(state.velocity)
    enabled = np.ones_like(state.history_valid)
    enabled[::2, 1] = False
    first = advance(state, .25, load, 1, constraint_valid=enabled).state
    _exact(first.history_valid, enabled)
    assert not first.multiplier[~enabled].any()
    second = advance(first, .5, load, 1)
    assert not second.initial_multiplier[~enabled].any()
    assert (second.claimed_slot[~enabled] == -1).all()
    cold = advance(second.state, .5, load, 0)
    assert not cold.state.history_valid.any()
    assert not cold.state.multiplier.any()
    _exact(cold.state.position, cold.predicted_position)


@pytest.mark.parametrize(('field', 'bad'), [
    ('node_id', [93, 11, 11, 21]), ('constraint_id', [51, 12, 51]), ('node_id', [93, -1, 67, 21]),
    ('constraint_id', [-1, 12, 80]), ('constraint_id', [1., 2., 3.]), ('endpoints', [[0, 1], [1, 2], [2, 4]]),
    ('endpoints', [[0, 1], [1, 2], [-1, 3]]), ('endpoints', [[0, 1], [1, 2], [3, 3]]),
])
def test_invalid_binding_atomic(dtype, field, bad):
    source = _seed(_reference_binding(dtype), 7)
    saved = _snapshot(source)
    with pytest.raises(ValueError):
        migrate(source, replace(source.binding, **{field: np.array(bad)}))
    for value, original in zip(source[1:], saved, strict=True):
        _exact(value, original)


def test_snapshot_and_bad_mask(dtype):
    ids = np.arange(4)
    binding = replace(_reference_binding(dtype), node_id=ids)
    ids[:] = -1
    _exact(binding.node_id, np.arange(4))
    assert not binding.node_id.flags.writeable
    state = _seed(binding, 7)
    for mask in (np.ones(7, int), np.ones((7, 1), bool)):
        with pytest.raises(ValueError):
            reset(state, mask)
