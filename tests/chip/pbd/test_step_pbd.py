"""Resident public PBD trajectories with independent, same-entry replay."""

from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import loader
from neuron_sim.pbd.core import step_pbd
from neuron_sim.pbd.core import pbd_step_state as ports
from neuron_sim.runtime import step_extension
from neuron_sim.sim import Sim
from neuron_sim.pbd.scheduling.pbd_mixed_schedule.reference import ScheduleFamily
from tests.support.cases.pbd_compare_frames import compare_frames, replay
from tests.support.cases.pbd_cycle_reference import distance_frame, mixed_rounds
from tests.runtime.test_step_extension_behaviour import XML
from tests.pbd.core.test_pbd_step_state import FRAME, MIXED, edges, scene
from tests.pbd.core.test_pbd_step_state import frame as solve_frame
from tests.support import extension_case_runner as gate

pytestmark = pytest.mark.chip


def _drive(frame):
    plan = frame.entry.plan
    count = len(frame.reset)
    values = dict(pbd_reset=frame.reset, pbd_acceleration=frame.inputs['acceleration'])
    if plan.schedule:
        values['pbd_groups'] = step_pbd._groups(plan, plan.schedule, count)
    for family, inputs in frame.inputs['families'].items():
        values[f'pbd_{family}_valid'] = inputs[3]
    return values


def _projection_terms(entry, result):
    """Recover each synchronous group's net addition by replaying schedule prefixes."""
    groups = [group for sweep in entry.plan.schedule for group in sweep if group]
    previous = result.data['predicted_position']
    yield previous
    for stop in range(1, len(groups) + 1):
        if stop == len(groups):
            current = result.data['position']
        else:
            schedule = (tuple(groups[:stop]),) + ((),) * (len(entry.plan.schedule) - 1)
            prefix = replace(entry.plan, schedule=schedule)
            current = replay(replace(entry, plan=prefix)).data['position']
        yield current.astype(float) - previous
        previous = current


def _expected(state, index, speed, entry):
    data = state.data
    values = {'pbd_' + name: step_pbd._pack(name, data[name])
              for name in ports.BINDING.writes if data[name].size}
    values.update(time=np.full(len(speed), (index + 1) * .5, np.float32),
                  qpos=speed * ((index + 1) * .5), qvel=speed)
    exact = {'time', 'qpos', 'qvel', 'pbd_original_position', 'pbd_correction',
             'pbd_history_timestep', 'pbd_history_compliance'}
    rules = {name: dict(kind='exact' if name in exact or value.dtype != np.float32 else 'float')
             for name, value in values.items()}
    duration = data['timestep'][:, None, None]
    positions = data['position'][None]
    if entry.plan.mode == 'mixed' and any(group for sweep in entry.plan.schedule for group in sweep):
        positions = np.stack(tuple(_projection_terms(entry, state)))
        rules['pbd_position'] = dict(kind='sum', rounds=len(entry.plan.schedule), terms=positions)
    difference = np.concatenate((positions, -data['original_position'][None]))
    rules['pbd_velocity'] = dict(kind='sum', rounds=1, terms=difference / duration)
    for family in ports.FAMILIES:
        name = 'pbd_' + family + '_residual'
        if name in values:
            rest = np.broadcast_to(data[family + '_rest'][:, None], values[name].shape)
            rules[name] = dict(kind='sum', rounds=1, terms=np.stack([values[name] + rest, -rest]))
    return values, rules


def _case(count, mode, seed):
    trajectory = compare_frames(count, mode)
    first = trajectory[0]
    model = loader.put_model(loader.compile_source(XML))
    extensions, initial = step_pbd.resident_config(model, first.entry.plan, local_reset=True,
                                                   enabled=np.ones(count, bool), **first.inputs)
    speed = np.random.default_rng(seed).integers(1, 9, (count, 1)).astype(np.float32) / 16
    drives = tuple(map(_drive, trajectory))

    def reference(entry):
        index = int(entry['time'][0] * 2)
        np.testing.assert_array_equal(entry['time'], index * .5)
        if not index:
            for name, value in initial.items():
                np.testing.assert_array_equal(entry[name], value, err_msg=name)
        for name, value in drives[index].items():
            np.testing.assert_array_equal(entry[name], value, err_msg=name)
        previous = None
        if index:
            prior = trajectory[index - 1].expected
            data = prior.data.copy()
            for name in ports.BINDING.writes:
                data[name] = entry['pbd_' + name].astype(data[name].dtype)
            previous = ports.StepState(prior.plan, data, committed=True)
        start = trajectory[index].bind(previous)
        return _expected(replay(start), index, speed, start)

    outputs, _ = _expected(first.expected, 0, speed, first.entry)
    return dict(capability='pbd', name=f'{mode}_{count}', source=XML, nenv=count,
                inputs=dict(qvel=speed), extensions=extensions, initial=initial, frames=drives,
                segments=tuple(item.binding.segment for item in extensions), models={},
                outputs=tuple(outputs), reference=reference)


def cases(capability, seed):
    if capability != 'pbd':
        raise ValueError('expected pbd')
    for mode in ('mixed', 'frame'):
        yield _case(129, mode, seed)


_CHAINED = ('position', 'velocity', 'history_multiplier', 'distance_multiplier', 'area_multiplier', 'angle_multiplier')


def _chained(snapshot, independent, replayed, rules):
    """The chip's state after a frame against the independent trajectory of compare_frames.

    The chip state S, the replay R of the frame from the chip's own entry and the independent state I satisfy
    S - I = (S - R) + (R - I). S - R is the chip's rounding in this frame, which gate.compare holds to the
    frame's rule (for a mixed-mode position, the 'sum' bound of its group terms: up to 3.7 times the
    single-value bound 16 eps (1 + |I|) in frame 0). R - I is the exact reference step carrying the chip's
    in-rule rounding of the earlier frames, and the five-frame ladder (time step .5) amplifies it: on the
    reference with 129 environments, a random one-ulp difference per frame in every written nonzero value
    reaches 8.7 (mixed mode) and 1.9 (frame mode) times the single-value bound by the last frame, and two ulps
    13 and 5 times. On a Trainium2 core the mixed ladder ends 1.4 (frame 3) and 9.0 (frame 4) single-value bounds
    from I, of which R - I carries 1.4 and 8.1, while each frame's own S - R stays within 2.4 bounds, inside its
    rule. A fixed single-value bound against I therefore holds only for a bit-identical device. Each
    state field must stay within the larger of the single-value bound and this frame's rule bound, plus
    |R - I|; with the byte-equal snapshot that _continuous asserts, S - R is the value gate.compare checked.
    """
    eps = 16 * np.finfo(np.float32).eps
    for name in _CHAINED:
        target = independent.data[name].astype(float)
        scale = abs(target)
        if name == 'velocity':
            scale = (abs(independent.data['original_position'].astype(float))
                     + abs(independent.data['position'].astype(float))) / .5
        bound = eps * (1 + scale)
        rule = rules.get('pbd_' + name)
        if rule is not None and rule['kind'] in ('float', 'sum'):
            want = np.asarray(replayed['pbd_' + name], float)
            if rule['kind'] == 'float':
                contract = gate.EPS * (abs(want) + 1)
            else:
                contract = gate.EPS * rule['rounds'] * (abs(np.asarray(rule['terms'], float)).sum(axis=0) + 1)
            bound = np.maximum(bound, contract)
        carried = abs(np.asarray(replayed['pbd_' + name], float) - target) if 'pbd_' + name in replayed else 0.
        error = abs(snapshot[name].astype(float) - target)
        ratio = float((error / (bound + carried)).max(initial=0.))
        assert ratio <= 1, (name, ratio)


def _continuous(case, trajectory):
    count = case['nenv']
    before = {}
    sim, _ = gate.warm_up(case, snapshot=before)
    sim.reset()
    sim.write(**case['inputs'])
    for frame, step in zip(case['frames'], trajectory, strict=True):
        sim.write(**frame)
        entry = sim.read(*before)
        for name, value in (before | frame).items():
            assert entry[name].tobytes() == value.tobytes(), name
        expected, rules = case['reference'](entry)
        gate.measure(sim, count, case['segments'])
        actual = sim.read(*case['outputs'])
        gate.compare(actual, expected, rules, count)
        for name in ('pbd_position', 'pbd_predicted_position'):
            assert actual[name][:, 0].tobytes() == case['initial']['pbd_position'][:, 0].tobytes()
        np.testing.assert_array_equal(actual['pbd_velocity'][:, 0], 0)
        before = sim.read(*before)
        for name in actual.keys() & before.keys():
            assert before[name].tobytes() == actual[name].tobytes(), name
        snapshot = {name: before['pbd_' + name] for name in ports.AXES}
        _chained(snapshot, step.expected, expected, rules)
        for name, target in expected.items():
            if name.endswith(('_multiplier', '_residual')):
                np.testing.assert_array_equal(actual[name][target == 0], 0, err_msg=name)


def test_continuous_chip():
    for mode in ('mixed', 'frame'):
        _continuous(_case(129, mode, 19), compare_frames(129, mode))


@pytest.mark.parametrize('mode', ['mixed', 'frame'])
@pytest.mark.parametrize('count', [1, 7])
def test_reference_continuity(mode, count):
    case = _case(count, mode, 19)
    speed = case['inputs']['qvel']
    entry = case['initial'].copy()
    for index, step in enumerate(compare_frames(count, mode)):
        entry.update(case['frames'][index], time=np.full(count, index * .5, np.float32))
        actual, rules = case['reference'](entry)
        expected, _ = _expected(step.expected, index, speed, step.entry)
        gate.compare(actual, expected, rules, count)
        entry.update(actual)


@pytest.mark.parametrize('mode', ['mixed', 'frame'])
def test_reject_wrong_step(mode):
    frames = compare_frames(7, mode)
    if mode == 'mixed':
        index = 0
        entry = frames[index].bind()
        closed = frames[2].entry.plan.schedule
        wrong = replay(replace(entry, plan=replace(entry.plan, schedule=closed)))
    else:
        index = 4
        entry = frames[index].bind(frames[index - 1].expected)
        stale = replace(frames[index], reset=np.zeros(7, bool)).bind(frames[index - 1].expected)
        for name in ports.STATE:
            if name.startswith('history_'):
                entry.data[name][-1] = stale.data[name][-1]
        wrong = replay(entry)
    speed = np.ones((7, 1), np.float32)
    expected, rules = _expected(frames[index].expected, index, speed, frames[index].entry)
    actual, _ = _expected(wrong, index, speed, entry)
    if mode == 'frame':
        assert np.any(actual['pbd_initial_multiplier'][-1] != 0)
    with pytest.raises(ValueError, match='pbd_'):
        gate.compare(actual, expected, rules, 7)


def _reference(plan, entry, enabled, groups):
    expected = {key: value.copy() for key, value in entry.items()}
    for name in ports.BINDING.writes:
        expected[name][enabled] = -1 if name.endswith('_slot') else 0
    expected['original_position'][enabled] = entry['position'][enabled]
    dt = entry['timestep'][0]
    nodes = [entry[name] for name in ('position', 'velocity', 'acceleration', 'inv_mass', 'valid')]
    families = {name: ScheduleFamily(plan.endpoints(name), entry[name + '_rest'], entry[name + '_compliance'],
                                     entry[name + '_valid']) for name in ports.FAMILIES}
    if plan.mode == 'mixed':
        for codes in np.unique(groups, axis=0):
            rows = enabled & (groups == codes).all(axis=(1, 2))
            schedule = [[tuple(name for bit, name in enumerate(ports.FAMILIES) if code & (1 << bit))
                         for code in sweep] for sweep in codes]
            rounds = list(mixed_rounds(dt, *nodes, families, schedule))
            for name in families:
                expected[name + '_multiplier'][rows] = rounds[-1].multiplier[name][rows]
                expected[name + '_residual'][rows] = np.stack([item.residual[name][rows] for item in rounds[1:]], 1)
            for name in ('position', 'velocity', 'predicted_position'):
                expected[name][rows] = getattr(rounds[-1], name)[rows]
    else:
        ids = entry['distance_id']
        family = families['distance']
        previous = [{} for _ in enabled]
        for row, slot in zip(*np.nonzero(entry['history_valid']), strict=True):
            material = entry['history_compliance'][row, slot]
            key = ids[row, slot], frozenset(family.endpoints[slot]), family.rest[row, slot], material > 0
            previous[row][key] = (entry['history_slot'][row, slot], entry['history_timestep'][row],
                                  material, entry['history_multiplier'][row, slot])
        result = distance_frame(dt, *nodes, family, ids, plan.iterations, previous)
        for name in ('position', 'velocity', 'predicted_position', 'initial_multiplier', 'claimed_slot'):
            expected[name][enabled] = getattr(result, name)[enabled]
        for name in ('distance_multiplier', 'history_multiplier'):
            expected[name][enabled] = result.multiplier[enabled]
        expected['history_valid'][enabled] = result.valid[enabled]
        expected['history_timestep'][enabled] = dt
        expected['history_slot'][enabled] = np.where(result.valid, np.arange(len(plan.distance)), -1)[enabled]
        expected['history_compliance'][enabled] = np.where(result.valid, family.compliance, 0)[enabled]
    return expected


# The float32 state a frame starts from (the chip's own previous frame) carries the rounding of that frame.
_CARRIED_INPUTS = ('position', 'velocity', 'history_multiplier')


def _carried(plan, entry, enabled, groups, expected, copies=4):
    """What one ulp of rounding in the entry state carries through the float32 reference step, per output value.

    Each of ``copies`` reference steps starts from the entry with every computed value of ``_CARRIED_INPUTS``
    (movable nodes, solved history rows) moved one ulp up or down at random. The largest distance of each float32
    output from the unperturbed reference is returned.

    Why this is the propagated bound. The device runs the reference's sequence of float32 operations: prediction,
    claims, seed, sweeps, velocity recovery. Every operation is within one rounding of the exact result: the
    divisions are correctly rounded (pbd_frame_history.kernel._divide), the inverse length is the GpSimd rsqrt
    (within 1 ulp), and the reference rounds too. To first order the device's distance from the reference is the
    sum over operations of (sensitivity of the output to that intermediate) x (the difference of its two
    roundings). Where the step is well conditioned the sensitivities are O(1) and the sum stays inside the
    single-value bound 16 eps (1 + |x|). Where it is not, one intermediate dominates: the node positions just before
    a short row's direction is taken. In frame mode, frame 1 disables row 0 of every fourth environment. The half
    seed of the remaining free rigid row (nodes 1 and 3, predicted length 0.80, seed -0.40 on each node) shrinks
    it to about 1e-3, so a rounding of those positions turns the pair by up to 1/1e-3 of it. The positions there
    are the entry positions under the near-identity maps x + dt (v + dt a) and x +- w s d, so a one-ulp change of
    the entry reaches them at the size of one rounding there and passes through the same sensitivity. The random
    signs over ``copies`` runs sample its largest effect. Measured on that frame's entry (envs 91 to 111): the
    float32 reference lies up to 6.3 single-value bounds from the step in float64. The spread is up to 13 bounds,
    and the float64 step lies within 0.59 (position) and 0.73 (velocity) of single + spread. In every other
    environment and frame the spread is below 0.13 bounds, so the check there is the single-value bound.
    """
    rng = np.random.default_rng(7)
    carried = {}
    for _ in range(copies):
        nudged = dict(entry)
        for name in _CARRIED_INPUTS:
            value = entry[name]
            moved = np.where(rng.random(value.shape) < .5, np.nextafter(value, np.inf),
                             np.nextafter(value, -np.inf)).astype(value.dtype)
            # only values a frame computes: the movable nodes and the solved history rows
            mask = entry['history_valid'] if name == 'history_multiplier' else (
                entry['valid'] & (entry['inv_mass'] > 0))[..., None]
            nudged[name] = np.where(mask, moved, value)
        result = _reference(plan, nudged, enabled, groups)
        for name, target in expected.items():
            if target.dtype == np.float32:
                spread = abs(result[name].astype(float) - target)
                carried[name] = np.maximum(carried.get(name, 0.), spread)
    return carried


def _check(actual, expected, enabled, carried=None):
    """Every state value within the single-value bound, plus ``carried`` (:func:`_carried`) where given."""
    carried = carried or {}
    worst = maximum = 0.
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == target.dtype
        assert_array_equal(value[~enabled], target[~enabled], err_msg=name)
        if target.dtype != np.float32 or name in ports.READ_ONLY + ('original_position', 'correction',
                                                                    'history_compliance', 'history_timestep'):
            assert_array_equal(value, target, err_msg=name)
            continue
        assert np.isfinite(value).all() and np.isfinite(target).all()
        scale = abs(target.astype(float))
        rounds = 1
        if name == 'velocity':
            scale = (abs(expected['original_position'].astype(float)) + abs(expected['position'].astype(float)))
            scale /= expected['timestep'][:, None, None]
        if name.endswith('_residual'):
            rest = expected[name.replace('_residual', '_rest')][:, None, :].astype(float)
            scale = abs(target + rest) + abs(rest)
            rounds = np.arange(1, target.shape[1] + 1)[None, :, None]
        if name.endswith(('_multiplier', '_residual')):
            assert_array_equal(value[target == 0], 0, err_msg=name)
        error = abs(value.astype(float) - target)
        bound = 16 * np.finfo(np.float32).eps * rounds * (1 + scale) + carried.get(name, 0.)
        ratio = (error / bound).max(initial=0.)
        assert ratio <= 1, (name, ratio)
        worst = max(worst, float(ratio))
        maximum = max(maximum, float(error.max(initial=0.)))
    return dict(max_ratio=worst, max_abs=maximum)


def _digest(state):
    return sha256(b''.join(state[name].tobytes() for name in sorted(state))).hexdigest()


@pytest.mark.parametrize('count', [128, 129])
def test_upload_committed_history(count):
    inputs = edges(count, np.float32)
    previous = ports.commit(ports.bind(FRAME, **inputs), solve_frame(inputs))
    slots = previous.data['history_slot'].copy()
    sim = Sim(XML, count, 'trn')
    enabled = np.zeros(count, bool)
    for invalid in (-2, 2**32):
        bad_slots = slots.copy()
        bad_slots[-1, 0] = invalid
        with pytest.raises(ValueError, match='unrepresentable'):
            step_pbd.enable(sim, FRAME, **inputs, old_outputs={'claimed_slot': bad_slots})
    step_pbd.enable(sim, FRAME, **inputs, previous=previous, enabled=enabled, old_outputs={'claimed_slot': slots})
    expected = previous.data['history_multiplier'].copy()
    assert expected[0, 0] != expected[-1, 0] != 0
    previous.data['history_multiplier'].fill(0)
    with pytest.raises(ValueError, match='not writable'):
        sim.write(pbd_history_multiplier=np.zeros_like(expected))
    state = step_pbd.read_state(sim)
    assert_array_equal(state['history_multiplier'], expected, strict=True)
    assert_array_equal(state['history_slot'], slots, strict=True)
    assert_array_equal(state['claimed_slot'], slots, strict=True)


def _check_upload(actual, initial):
    for name, value in initial.items():
        assert_array_equal(actual[name], value, strict=True, err_msg=name)


def test_detect_missing_upload():
    initial = ports.bind(FRAME, **edges(129, np.float32)).data
    initial['predicted_position'][-1] = 17
    missing = dict(initial, predicted_position=np.zeros_like(initial['predicted_position']))
    with pytest.raises(AssertionError, match='predicted_position'):
        _check_upload(missing, initial)


def _run(plan, count):
    inputs = (scene if plan == MIXED else edges)(count, np.float32)
    inputs['families']['distance'][0][:] += 2**40
    inputs['velocity'][:, 1, 2] = np.arange(count) / 1024
    initial = ports.bind(plan, **inputs).data
    old = {name: value for name, value in initial.items() if name in ports.SCRATCH and value.dtype == np.float32}
    for index, value in enumerate(old.values()):
        value[:] = (np.arange(count) + 10 * (index + 1)).reshape(count, *([1] * (value.ndim - 1)))
    enabled = np.ones(count, bool)
    enabled[[1, -2]] = False
    sim = Sim(XML, count, 'trn')
    step_pbd.enable(sim, plan, **inputs, enabled=enabled.copy(), old_outputs=old)
    segments = [item.binding.segment for item in step_extension.declarations(sim._model)]
    assert len(segments) == (3 if plan == MIXED else 2)
    _check_upload(step_pbd.read_state(sim), initial)
    controls = sim.read('pbd_enabled', 'pbd_groups')
    assert_array_equal(controls['pbd_enabled'], enabled)
    sim.step()
    sim.reset()
    previous = initial
    frames = []
    for index in range(3):
        if index == 1:
            enabled[[0, 1]] = [False, True]
            mask = initial['distance_valid'].copy()
            mask[3::4, 0] = False
            schedule = ((('distance',), ('area',)), (('angle',),)) if plan == MIXED else None
            step_pbd.set_activity(sim, schedule=schedule, distance=mask, enabled=enabled)
            force = np.zeros((2, 4, 3), np.float32)
            force[:, 1, 2] = [.25, -.5]
            sim.write(env_ids=[2, count - 1], pbd_acceleration=force)
            previous['distance_valid'][:] = mask
            previous['acceleration'][[2, -1]] = force
        if index == 2:
            reset = [2, count - 1]
            sim.reset(reset)
            for key in previous:
                previous[key][reset] = initial[key][reset]
            mask[:] = True
            step_pbd.set_activity(sim, distance=mask)
            previous['distance_valid'][:] = mask
        entry = step_pbd.read_state(sim)
        _check_upload(entry, previous)
        activity = sim.read('pbd_enabled', 'pbd_groups')
        assert_array_equal(activity['pbd_enabled'], enabled)
        groups = activity['pbd_groups']
        if plan == MIXED:
            if index == 0:
                assert_array_equal(groups, np.broadcast_to([[5, 0, 2], [1, 6, 0]], groups.shape))
            else:
                switched = np.broadcast_to([[1, 4, 0], [2, 0, 0]], groups.shape).copy()
                if index == 2:
                    switched[reset] = controls['pbd_groups'][reset]
                assert_array_equal(groups, switched)
        expected = _reference(plan, entry, enabled, groups)
        carried = _carried(plan, entry, enabled, groups, expected)
        sample = gate.measure(sim, count, segments)
        actual = step_pbd.read_state(sim)
        errors = _check(actual, expected, enabled, carried)
        launches = [event for step in sample['plan']['steps'] if step['segment'] in segments
                    for event in step['launches']]
        allocations = {item.binding.segment: item.kernel.sbuf_allocated
                       for item in step_extension.declarations(sim._model)}
        assert all(0 < size <= 212984 for size in allocations.values())
        frames.append(dict(entry=_digest({**entry, **activity}), output=_digest(actual), **errors,
                           launches=launches, sbuf_allocated=allocations,
                           host_copies=sample['accounting']['host_copies'],
                           executes=len(sample['execute_seconds']), wall_seconds=sample['wall_seconds']))
        previous = actual
    return dict(mode=plan.mode, nenv=count, frames=frames), actual, expected, enabled, carried


@pytest.fixture(scope='module', params=[(plan, count) for plan in (MIXED, FRAME) for count in (128, 129)])
def trajectory(request):
    return _run(*request.param)


def test_resident_batches(trajectory):
    report, *_ = trajectory
    for frame in report['frames']:
        assert frame['host_copies'] == 0
        assert [event['nenv'] for event in frame['launches']] == (
            [128] + ([1] if report['nenv'] == 129 else [])) * (3 if report['mode'] == 'mixed' else 2)


def test_reset_and_reactivation(trajectory):
    report, actual, *_ = trajectory
    if report['mode'] == 'frame':
        assert_array_equal(actual['claimed_slot'][[2, -1]], -1)
        assert actual['initial_multiplier'][4, 0] != 0
        assert actual['claimed_slot'][3, 0] == -1
    else:
        assert np.any(actual['area_multiplier'][2])
        assert np.any(actual['angle_multiplier'][4])


@pytest.mark.parametrize('fault', ['row', 'stale', 'missing', 'drift'])
def test_detect_corruption(trajectory, fault):
    report, actual, expected, enabled, carried = trajectory
    corrupted = {key: value.copy() for key, value in actual.items()}
    if fault == 'row':
        corrupted['position'][-1] = actual['position'][0]
    elif fault == 'stale':
        name = 'initial_multiplier' if report['mode'] == 'frame' else 'distance_multiplier'
        corrupted[name][2] = actual[name][4]
    elif fault == 'drift':
        # one coordinate three bounds (single-value bound plus the carried term) from the reference
        target = expected['position'][5, 1, 0].astype(float)
        bound = 16 * np.finfo(np.float32).eps * (1 + abs(target)) + carried['position'][5, 1, 0]
        corrupted['position'][5, 1, 0] = target + 3 * bound
    else:
        corrupted['predicted_position'][-2] = 0
    with pytest.raises(AssertionError):
        _check(corrupted, expected, enabled, carried)
