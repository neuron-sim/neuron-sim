"""Public Trainium cloth frames, graded from the actual post-event entry.

Public cloth steps, with explicit readback only between complete device frames.
"""

from collections import Counter
from contextlib import ExitStack
from functools import partial
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.runtime import launcher
from neuron_sim.cloth.core import step_cloth
from neuron_sim.runtime.accounting import Recorder
from neuron_sim.cloth.core import cloth_step_state as state
from tests.support.cases import cloth_compare_frames as panel
from tests.support import extension_case_runner as gate
from neuron_sim.runtime import step_extension
from neuron_sim.sim import Sim
from neuron_sim.cloth.core.cloth_batch_state import reference as cloth
from tests.support.cases import cloth_compare_frames
from tests.cloth.core.test_step_cloth_behaviour import XML, _compare
from tests.cloth.core.test_cloth_step_entry import AIR, DT, MODULI, _mixed_reference
from tests.cloth.core.test_cloth_batch_state import CREASE, SEAM, binding, masks, shuffled
from tests.support.extension_case_runner import measure

pytestmark = pytest.mark.chip

FIELDS = state.STATE + state.SCRATCH
FLOATS = (*state.SCRATCH, 'position', 'velocity', 'rest_angle', 'seam_damage')
SEGMENTS = ('cloth_step_entry', 'cloth_prepare', 'cloth_faces', 'cloth_history', 'cloth_sums', 'cloth_nodes')


def _fields(data, names=FIELDS):
    return {name: getattr(data, name) for name in names}


def _snapshot(model, values):
    return model.data_class(len(values['env_id']), np.float32, **{name: values[name] for name in FIELDS})


def _reference(model, entry):
    expected, thresholds = panel.replay(model, _snapshot(model, entry))
    gate.require(not thresholds, 'ambiguous seam decision')
    rules = {name: dict(kind='float' if name in FLOATS else 'exact') for name in FIELDS}
    return _fields(expected), rules


def _case(nenv, seed):
    model, initial = panel.panel(nenv)
    loaded = panel.prepare(model, initial, 'load')
    speed = np.random.default_rng(seed).uniform(.1, .5, (nenv, 1)).astype(np.float32)
    return dict(capability='cloth', name=f'panel_{nenv}', nenv=nenv, source=XML,
                extensions=(step_cloth.extension(model, **panel.PARAMETERS),), initial=_fields(loaded, state.STATE),
                inputs=dict(qvel=speed), read_inputs=('qpos', 'qacc_warmstart'),
                frames=({}, {}, {}, {}), outputs=FIELDS, segments=SEGMENTS, reference=partial(_reference, model))


def cases(capability, seed):
    gate.require(capability == 'cloth', 'expected cloth')
    for nenv in (1, 7):
        yield _case(nenv, seed)


def _transfers(sim):
    report = sim.accounting()
    return {**report['copies'], **{key: report['totals'][key] for key in ('bytes_in', 'bytes_out')}}


def _digest(values):
    return {name: gate.digest(value) for name, value in values.items()}


def _measure_tail(sim, nenv):
    from neuron_sim.runtime import device as _device
    runtime = type(_device._runtime()[1])
    execute = runtime.execute
    times = []

    def observed(*args, **kwargs):
        start = perf_counter()
        result = execute(*args, **kwargs)
        times.append(perf_counter() - start)
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(runtime, 'execute', observed))
        for method in ('tensor_read', 'tensor_write', 'tensor_read_to_pybuffer', 'tensor_write_from_pybuffer',
                       'allocate_tensor'):
            stack.enter_context(patch.object(runtime, method, side_effect=AssertionError(method)))
        start = perf_counter()
        sim.step(1)
        wall = perf_counter() - start
    return dict(plan=launcher.last_run(), accounting=sim.accounting(), execute_seconds=times,
                wall_seconds=wall, env_per_second=nenv / wall)


def _cycle(case):
    from neuron_sim.runtime import device as _device
    model = case['extensions'][0].material[0]
    nenv = case['nenv']
    initial = {}
    sim, allocations = gate.warm_up(case, snapshot=initial)
    runtime = type(_device._runtime()[1])
    allocate = runtime.allocate_tensor
    sizes = []

    def observe(*args, **kwargs):
        tensor = allocate(*args, **kwargs)
        sizes.append(int(kwargs['size'] if 'size' in kwargs else args[1]))
        return tensor

    with patch.object(runtime, 'allocate_tensor', observe):
        sim.step(1)
    allocations['tensors'] += len(sizes)
    allocations['bytes'] += sum(sizes)
    sim.reset()
    sim.write(**case['inputs'])
    restored = sim.read(*initial)
    assert _digest(restored) == _digest(initial)
    previous = _snapshot(model, restored)
    samples, records = [], []
    result = dict(warmup_steps=2, warmup_allocations=allocations, restored_sha256=_digest(restored),
                  restore_transfers=_transfers(sim), frames=samples)
    for index, phase in enumerate(panel.PHASES):
        start = _transfers(sim)
        expected = previous if index == 0 else panel.prepare(model, previous, phase)
        if phase == 'unload':
            step_cloth.write_position(sim, expected.position)
        elif phase == 'reset':
            step_cloth.reset_rows(sim, np.flatnonzero(previous.env_id % 3 == 0))
        entry = sim.read(*initial)
        assert _digest(_fields(expected)) == {name: gate.digest(entry[name]) for name in FIELDS}
        np.testing.assert_array_equal(entry['time'], index * panel.DT)
        reference, rules = case['reference'](entry)
        boundary = {key: value - start[key] for key, value in _transfers(sim).items()}
        sample = _measure_tail(sim, nenv)
        output = sim.read(*FIELDS)
        previous = _snapshot(model, output)
        sample.update(phase=phase, entry_sha256=_digest(entry), before_step=boundary, readback=_transfers(sim),
                      checks=gate.compare(output, reference, rules, nenv),
                      broken=int(np.count_nonzero(entry['seam_active'] & ~previous.seam_active)))
        samples.append(sample)
        records.append((_snapshot(model, entry), previous))
    return result, records


def collect():
    case = _case(129, 0)
    record = dict(capability='cloth', device='trn', case=case['name'], nenv=case['nenv'], seed=0,
                  case_module='tests.chip.cloth.test_step_cloth',
                  required_segments=SEGMENTS, levels={})
    records = {}
    try:
        for level in ('3', '4'):
            record['levels'][level], records[level] = _cycle(case)
    finally:
        launcher.set_recorder(None)
    return record, records


@pytest.fixture(scope='module')
def run():
    return collect()


@pytest.fixture(scope='module', params=('3', '4'))
def cycle(run, request):
    return run[0]['levels'][request.param], run[1][request.param]


def _check_tail(frame, nenv):
    """The step splices only the final partial batch, not each full batch."""
    plan = frame['plan']
    assert plan['device'] == 'trn' and plan['execution'] == 'chip' and plan['nstep'] == 1
    assert [step['segment'] for step in plan['steps'][-2:]] == ['integrate_euler', SEGMENTS[0]]
    recorder = Recorder()
    for step in plan['steps']:
        assert step['device'] == 'trn' and step['execution'] == step['executed'] == 'chip'
        assert step['nenv'] == nenv and step['uploads'] == step['bytes_in'] == 0
        counts = Counter()
        leaves = step['launches']
        for index, event in enumerate(leaves):
            name = event['kernel']
            if name == 'resident_splice':
                assert step['segment'] == SEGMENTS[0] and event['batch'] == 1 and event['nenv'] == 1
            else:
                assert leaves[index - index % 2]['kernel'] == name and event['nenv'] == (128, 1)[index % 2]
            assert event['executed'] == 'chip' and not event.get('simulate_compiled')
            assert gate.positive(event['seconds']) and 0 < event['sbuf_peak'] <= 212984
            assert sum(event['instructions'].values()) > 0
            counts.update(event['instructions'])
            recorder.record(step['segment'], 'trn', event['seconds'], kernel=name, nenv=event['nenv'],
                            instructions=event['instructions'], sbuf_peak=event['sbuf_peak'])
        assert step['instructions'] == dict(counts)
        assert step['sbuf_peak'] == max((event['sbuf_peak'] for event in leaves), default=0)
    report = recorder.report()
    assert report == frame['accounting']
    for elapsed, event in zip(frame['execute_seconds'], report['launches'], strict=True):
        assert 0 < elapsed <= event['seconds']
    assert frame['wall_seconds'] >= report['totals']['seconds']
    assert frame['env_per_second'] == nenv / frame['wall_seconds']


def _check_record(result, nenv):
    assert result['warmup_allocations']['bytes'] > 0 and result['restore_transfers']['bytes_in'] > 0
    assert [frame['phase'] for frame in result['frames']] == list(panel.PHASES)
    for frame in result['frames']:
        _check_tail(frame, nenv)
        assert frame['accounting']['host_copies'] == frame['accounting']['host_segments'] == 0
        assert frame['before_step']['bytes_out'] > 0 and frame['readback']['bytes_out'] > 0
        assert bool(frame['before_step']['bytes_in']) == (frame['phase'] in ('unload', 'reset'))
        assert frame['checks'].keys() == set(FIELDS)
        for name, check in frame['checks'].items():
            if name in FLOATS:
                assert check['max_ratio'] <= 1
            else:
                assert check['actual_sha256'] == check['reference_sha256']
        entry_step, = [step for step in frame['plan']['steps'] if step['segment'] == SEGMENTS[0]]
        assert sum(event['kernel'] == 'resident_splice' for event in entry_step['launches']) == len(state.BINDING.writes)
        assert [(event['kernel'], event['nenv']) for event in entry_step['launches']
                if event['kernel'] != 'resident_splice'] == [
            (name, rows) for name in SEGMENTS[1:] for rows in (128, 1)]


def test_measured_steps(cycle):
    result, records = cycle
    _check_record(result, records[0][0].nenv)
    for frame, (entry, actual) in zip(result['frames'], records, strict=True):
        for name in FIELDS:
            assert frame['entry_sha256'][name] == gate.digest(getattr(entry, name))
            assert frame['checks'][name]['actual_sha256'] == gate.digest(getattr(actual, name))


def test_fixed_and_shared(cycle):
    _, records = cycle
    for entry, actual in records:
        fixed = entry.fixed
        np.testing.assert_array_equal(fixed.sum(axis=1), 2)
        np.testing.assert_array_equal(actual.position[fixed], entry.position[fixed])
        np.testing.assert_array_equal(actual.velocity[fixed], 0.)
        np.testing.assert_array_equal(actual.reaction[fixed], -actual.total_force[fixed])
        np.testing.assert_array_equal(actual.reaction[~fixed], 0.)
        for node in (0, 1):
            terms = np.array([actual.triangle_force[:, 0, node], actual.triangle_force[:, 1, 1 - node],
                              actual.bending_force[:, 0, node], actual.external_force[:, node]], float)
            assert terms[0].any() and terms[1].any()
            assert np.all(abs(actual.total_force[:, node] - terms.sum(axis=0)) <= gate.EPS * (1 + abs(terms).sum(0)))
    assert not np.array_equal(records[0][1].triangle_force, records[1][1].triangle_force)


def test_staggered_seams(cycle):
    result, records = cycle
    assert sum(frame['broken'] > 0 for frame in result['frames'][:4]) >= 3
    for entry, actual in records:
        assert np.all(actual.seam_damage >= entry.seam_damage)
        np.testing.assert_array_equal(actual.seam_active, actual.seam_damage < 1)
        np.testing.assert_array_equal(actual.point_force[~actual.seam_active], 0.)
        np.testing.assert_array_equal(actual.external_force[~actual.seam_active[:, 0]], 0.)


def test_history_and_local_reset(cycle):
    _, records = cycle
    first, loaded = records[0]
    assert np.all(first.rest_angle != loaded.rest_angle)
    before, reset, free = records[-3][1], records[-2][0], records[-1][1]
    selected = before.env_id % 3 == 0
    assert (~before.seam_active[selected]).any() and (~before.seam_active[~selected]).any()
    assert reset.seam_active[selected].all()
    for name in FIELDS:
        np.testing.assert_array_equal(getattr(reset, name)[~selected], getattr(before, name)[~selected], strict=True)
    np.testing.assert_array_equal(free.total_force[selected], 0.)
    assert free.env_id[-1] == 128 and not np.array_equal(free.position[-1], free.position[0])


@pytest.mark.parametrize('name', ['triangle_force', 'seam_damage', 'faces', 'rest_angle'])
def test_reject_stale_or_corrupt_exit(cycle, name):
    _, records = cycle
    entry, actual = records[1 if name == 'triangle_force' else 0]
    model, _ = panel.panel(entry.nenv)
    reference, rules = _reference(model, _fields(entry))
    corrupted = _fields(actual)
    corrupted[name] = getattr(entry, name).copy()
    if name == 'faces':
        corrupted[name][-1, 0, 0] += 1
    with pytest.raises(ValueError, match=name):
        gate.compare(corrupted, reference, rules, entry.nenv)


def _run(model, entry, frames, **parameters):
    from neuron_sim.runtime import conv as _conv, device as _device
    from neuron_sim.cloth.core.cloth_step_entry import kernel as cloth_step_entry
    SEGMENT = cloth_step_entry.BINDING.segment
    sim = Sim(XML, entry.nenv, 'trn')
    speed = np.arange(1, entry.nenv + 1, dtype=np.float32)[:, None] / 8
    sim.write(qvel=speed)
    step_cloth.enable(sim, model, entry, **parameters)
    assert sim.accounting()['copies']['in'] > 0
    sim.forward()
    assert SEGMENT not in [step['segment'] for step in launcher.last_run()['steps']]
    sim.step(0)
    for key, value in step_extension.read_state(sim).items():
        equal(value, getattr(entry, key), strict=True, err_msg=key)
    snapshots = [entry]
    stages = ['faces', 'history', 'sums', 'nodes'] if model.nface else ['nodes']
    batches = [min(128, entry.nenv - start) for start in range(0, entry.nenv, 128)]
    runtime, _ = _device._runtime()
    for frame in range(1, frames + 1):
        with patch.object(_device, '_upload_batch', side_effect=AssertionError('unexpected upload')), patch.object(
                runtime.NrtpyTensor, 'numpy', side_effect=AssertionError('unexpected readback')):
            if frame > 1 and entry.nenv <= 128:
                measure(sim, entry.nenv, [SEGMENT, *('cloth_' + stage for stage in stages)])
            else:
                sim.step()
        run = launcher.last_run()
        assert run['device'] == 'trn' and run['execution'] == 'chip'
        assert [step['segment'] for step in run['steps'][-2:]] == ['integrate_euler', SEGMENT]
        record, = [step for step in run['steps'] if step['segment'] == SEGMENT]
        assert record['uploads'] == record['bytes_in'] == 0
        assert sim.accounting()['host_copies'] == sim.accounting()['host_segments'] == 0
        leaves = [item for item in record['launches'] if item['kernel'] != 'resident_splice']
        assert [(item['kernel'], item['nenv']) for item in leaves] == [
            ('cloth_' + stage, rows) for stage in ['prepare', *stages] for rows in batches]
        for item in leaves:
            assert item['executed'] == 'chip' and item['seconds'] > 0
            assert 0 < item['sbuf_peak'] <= _conv.CAPACITY
        equal(sim.read('qpos')['qpos'], speed * DT * frame)
        snapshots.append(model.data_class(entry.nenv, np.float32, **step_extension.read_state(sim)))
    return model, snapshots


@pytest.fixture(scope='module', name='panel')
def kernel_panel():
    model, initial = cloth_compare_frames.panel(7)
    return _run(model, cloth_compare_frames.prepare(model, initial, 'load'), 4, **cloth_compare_frames.PARAMETERS)


@pytest.fixture(scope='module')
def strip():
    model = state.bind(binding(np.float32))
    ids = np.arange(129)
    initial = shuffled(model.binding, ids, masks(ids + 1), 341)
    initial.position[-1, 0, 1] += .125
    initial.velocity[-1, 1, 2] -= .25
    return _run(model, state.pack(model, initial), 2, damping=.125, crease=CREASE, seam=SEAM, **AIR, **MODULI)


def _panel_reference(model, entry):
    expected, thresholds = cloth_compare_frames.replay(model, entry)
    assert thresholds == 0
    return expected


@pytest.mark.parametrize('scene', ['panel', 'strip'])
def test_continuous(request, scene):
    model, snapshots = request.getfixturevalue(scene)
    reference = _panel_reference if scene == 'panel' else _mixed_reference
    independent = snapshots[0]
    for before, after in zip(snapshots[:-1], snapshots[1:], strict=True):
        _compare(after, reference(model, before))
        independent = reference(model, independent)
        _compare(after, independent, trajectory=True)


def test_fixed_ends(panel):
    _, (initial, *frames) = panel
    fixed = initial.fixed
    equal(fixed.sum(axis=1), 2)
    for frame in frames:
        equal(frame.position[fixed], initial.position[fixed], strict=True)
        equal(frame.velocity[fixed], 0.)
        equal(frame.reaction[fixed], -frame.total_force[fixed], strict=True)
        assert frame.reaction.any() and frame.velocity[~fixed].any()


def test_shared_faces(panel):
    model, (initial, first, second, *_) = panel
    assert first.triangle_force[:, 0, 1].any() and first.triangle_force[:, 1, 0].any()
    assert (first.rest_angle != initial.rest_angle).any()
    with pytest.raises(AssertionError, match='triangle_force'):
        _compare(second.replace(triangle_force=first.triangle_force), _panel_reference(model, first))


def test_seam_commit(panel):
    model, (_, first, second, third, _) = panel
    failed = first.seam_active & ~second.seam_active
    assert failed.any() and second.seam_active.any()
    equal(second.seam_damage[failed], 1.)
    equal(third.seam_active[failed], False)
    equal(third.point_force[failed], 0.)
    stale = second.replace(seam_damage=first.seam_damage, seam_active=first.seam_active)
    with pytest.raises(AssertionError):
        _compare(third, _panel_reference(model, stale))


def test_dynamic_slots(strip):
    model, (initial, *frames) = strip
    assert np.unique(initial.faces, axis=0).shape[0] > 1
    spare = np.arange(model.nnode) >= initial.count[:, None]
    assert spare.any() and initial.count.max() == model.nnode
    for frame in frames:
        for key in state.IDENTITY:
            equal(getattr(frame, key), getattr(initial, key), strict=True)
        equal(frame.position[spare], initial.position[spare], strict=True)
        equal(frame.total_force[spare], 0.)


def test_tail_isolation(strip):
    model, (_, first, second) = strip
    expected = _mixed_reference(model, first)
    mixed = second.position.copy()
    mixed[-1] = mixed[0]
    with pytest.raises(AssertionError, match='position'):
        _compare(second.replace(position=mixed), expected)


def test_no_faces():
    points = np.eye(3, dtype=np.float32)
    model = state.bind(cloth.bind(points, points / 8, np.empty((0, 3), int), 1., 1., 3))
    initial = state.pack(model, cloth.create(model.binding, [17]))
    _, (_, result) = _run(model, initial, 1)
    _compare(result, initial.replace(position=initial.position + DT * initial.velocity))


@pytest.mark.parametrize('case', ['empty', 'precision', 'count', 'mask'])
def test_snapshot_guard(case):
    model, entry = cloth_compare_frames.panel(0 if case == 'empty' else 7)
    sim = Sim(XML, 1 if case == 'count' else entry.nenv, 'trn')
    if case == 'precision':
        entry = entry.replace(dtype=np.float64, **{spec.name: getattr(entry, spec.name).astype(np.float64)
                                                  for spec in state.FIELDS if spec.kind == 'real'})
    if case == 'mask':
        entry = entry.replace(seam_active=entry.seam_active.astype(np.int32))
    with pytest.raises(ValueError):
        step_cloth.enable(sim, model, entry)
    assert not step_extension.read_state(sim)
