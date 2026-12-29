"""Continuous split-cloth events against the material-key reference."""

import re

import mujoco
import numpy as np
import pytest

from neuron_sim.coupling.cloth_rigid import cloth_rigid_step as step
from neuron_sim.sim import Sim
from tests.support.cases import cloth_rigid_sequence as sequence
from tests.support.cases import cloth_attachment_reference as material
from tests.coupling.cloth_rigid.test_cloth_rigid_step_behaviour import _case
from tests.support import extension_case_runner
from tests.support.extension_case_runner import compare, digest, measure

pytestmark = pytest.mark.chip

SOURCE = sequence.SOURCE.replace('<freejoint/>', '<freejoint name="root"/>', 1).replace(
    '</mujoco>', '<actuator><motor joint="root"/></actuator></mujoco>').replace(
    'gravity="0 0 0"/>', 'gravity="0 0 0"><flag contact="disable"/></option>')
PARAMETERS = dict(seam=dict(stiffness=1.5), lame_lambda=0., lame_mu=0., bending_stiffness=0.)
OUTPUTS = (*sequence.OUTPUTS, 'cloth_fixed', 'cloth_seam_damage', 'cloth_external_force', 'cloth_reaction',
           'qfrc_coupling', 'qfrc_actuator', 'qpos', 'qvel', 'time')


def _rotate(quat, vector, inverse=False):
    rotation = quat.astype(float)
    if inverse:
        rotation[..., 1:] *= -1
    result = np.empty_like(vector, dtype=float)
    for index in np.ndindex(vector.shape[:2]):
        mujoco.mju_rotVecQuat(result[index], vector[index].astype(float), rotation[index])
    return result.astype(np.float32)


def _world(value):
    return np.pad(value, ((0, 0), (1, 0), (0, 0)))


def reference(entry):
    size = len(entry['qpos'])
    pose = entry['qpos'].reshape(size, 2, 7)
    speed = entry['qvel'].reshape(size, 2, 6)
    quat = pose[..., 3:]
    boundary = dict(exchange_xpos=pose[..., :3], exchange_xquat=quat, exchange_body_velocity=speed[..., :3],
                    exchange_omega=_rotate(quat, speed[..., 3:]))
    command = entry['cloth_seam_command']
    active = np.where(command < 0, entry['cloth_seam_active'], command != 0)
    inputs = entry | boundary
    inputs.update(cloth_seam_active=active, exchange_body=entry['exchange_body'] - 1)
    expected, rules = sequence.reference(inputs)
    terms = rules['cloth_total_force']['terms']
    terms[0] *= 1. - entry['cloth_seam_damage'].astype(float)[..., None]
    total = np.sum(terms, axis=0)
    velocity = np.where(entry['cloth_fixed'][..., None], 0., entry['cloth_velocity'] +
                        sequence.DT * total / entry['cloth_mass'][..., None])
    expected.update(cloth_total_force=total.astype(np.float32), cloth_velocity=velocity.astype(np.float32),
                    cloth_position=(entry['cloth_position'] + sequence.DT * velocity).astype(np.float32))
    expected['exchange_body'] = entry['exchange_body']
    force = expected['exchange_body_force']
    torque = _rotate(quat, expected['exchange_body_torque'], True)
    coupling = np.concatenate((force, torque), axis=2).reshape(size, 12)
    next_pose = np.concatenate((expected['exchange_xpos'], expected['exchange_xquat']), axis=2)
    spin = _rotate(quat, expected['exchange_omega'], True)
    next_speed = np.concatenate((expected['exchange_body_velocity'], spin), axis=2)
    # The cloth's load stays in qfrc_coupling; the motor has no control, so qfrc_actuator is zero.
    expected.update(qfrc_coupling=coupling, qfrc_actuator=np.zeros_like(coupling), qpos=next_pose.reshape(size, 14),
                    qvel=next_speed.reshape(size, 12), time=entry['time'] + sequence.DT)
    for key in ('exchange_body_force', 'exchange_body_torque'):
        expected[key] = _world(expected[key])
        rules[key]['terms'] = [_world(term) for term in rules[key]['terms']]
    expected.update({key: _world(value) for key, value in boundary.items()})
    expected['exchange_xquat'][:, 0, 0] = 1
    expected.update(cloth_fixed=entry['cloth_fixed'], cloth_seam_damage=entry['cloth_seam_damage'],
                    cloth_external_force=rules['cloth_total_force']['terms'][0].astype(np.float32),
                    cloth_reaction=np.where(entry['cloth_fixed'][..., None], -expected['cloth_total_force'], 0.))
    for key in expected.keys() - rules.keys():
        rules[key] = dict(kind='exact' if key in ('cloth_fixed', 'cloth_seam_damage', 'time') else 'float')
    return expected, rules


def _scenario(size, seed, fixed):
    mesh, events = _case(size, bool(seed % 2))
    initial = next(sequence.sequence(size, seed))
    snapshot, links = events[0]
    if not fixed:
        snapshot = snapshot.replace(fixed=initial['cloth_fixed'])
    snapshot.seam_damage[:, 0] = np.linspace(.125, .375, size, dtype=np.float32)
    links = dict(links, attachment_id=initial['exchange_attachment_id'])
    quat = initial['exchange_xquat']
    spin = _rotate(quat, initial['exchange_omega'], True)
    inputs = dict(qpos=np.concatenate((initial['exchange_xpos'], quat), axis=2).reshape(size, 14),
                  qvel=np.concatenate((initial['exchange_body_velocity'], spin), axis=2).reshape(size, 12))
    frames = []
    previous = snapshot.seam_active
    for tick, (data, table) in enumerate(events):
        seam, active = data.seam_active.copy(), table['active'].copy()
        if tick == 4:
            seam ^= True
            active[:, 0] ^= True
        frames.append(dict(cloth_seam_command=np.where(seam == previous, -1, seam).astype(np.int32),
                           exchange_active=active, exchange_attachment_face=table['attachment_face'].astype(np.int32)))
        previous = seam
    return mesh, snapshot, links, inputs, frames


def cases(capability, seed):
    from neuron_sim.coupling.cloth_rigid import cloth_rigid_resident as resident

    SEGMENTS = (resident.STEP.segment, 'cloth_rigid_boundary', 'resident_cloth_material', 'cloth_faces',
                'cloth_history', 'cloth_sums', 'cloth_nodes', 'resident_cloth_mask', 'cloth_rigid_exchange',
                'resident_cloth_commit', 'cloth_rigid_project')
    if capability != 'cloth_rigid':
        raise ValueError(capability)
    for size in (128, 1, 256):
        for fixed in (False, True):
            mesh, snapshot, links, inputs, frames = _scenario(size, seed + int(fixed), fixed)
            item, initial = step.resident_extension(mesh, snapshot, links, nbody=3, dt=material.DT, **PARAMETERS)
            yield dict(name=f'cloth_rigid_{size}_{"fixed" if fixed else "free"}', capability=capability, nenv=size,
                       source=SOURCE, extensions=step._items(item), initial=initial, inputs=inputs, frames=frames,
                       reference=reference, outputs=OUTPUTS, segments=SEGMENTS, models={})


def test_trajectory_inputs():
    scenarios = list(cases('cloth_rigid', 0))
    coverage = []
    for case in scenarios:
        size, initial = case['nenv'], case['initial']
        fixed = bool(initial['cloth_fixed'].any())
        coverage.append((size, fixed))
        assert np.all(initial['cloth_fixed'].any(axis=1) == fixed)
        assert np.all(initial['cloth_seam_damage'] > 0)
        assert len(case['frames']) == 8
        seam = initial['cloth_seam_active']
        trajectory = sequence.sequence(size, int(fixed))
        for tick, (frame, state) in enumerate(zip(case['frames'], trajectory, strict=True)):
            assert frame.keys() == {'cloth_seam_command', 'exchange_active', 'exchange_attachment_face'}
            if tick == 0:
                for name in ('cloth_position', 'cloth_velocity', 'cloth_node_id', 'exchange_attachment_id'):
                    np.testing.assert_array_equal(initial[name], state[name])
            command = frame['cloth_seam_command']
            seam = np.where(command < 0, seam, command != 0)
            np.testing.assert_array_equal(seam, state['cloth_seam_active'])
            for name in ('exchange_active', 'exchange_attachment_face'):
                np.testing.assert_array_equal(frame[name], state[name])
    assert sorted(coverage) == [(size, fixed) for size in (1, 128, 256) for fixed in (False, True)]


@pytest.fixture(scope='module')
def replay():
    from neuron_sim.coupling.cloth_rigid import cloth_rigid_resident as resident

    SEGMENTS = (resident.STEP.segment, 'cloth_rigid_boundary', 'resident_cloth_material', 'cloth_faces',
                'cloth_history', 'cloth_sums', 'cloth_nodes', 'resident_cloth_mask', 'cloth_rigid_exchange',
                'resident_cloth_commit', 'cloth_rigid_project')
    size = 256
    mesh, snapshot, links, inputs, frames = _scenario(size, 19, True)
    sim = Sim(SOURCE, size, device='trn')
    step.enable(sim, mesh, snapshot, links, **PARAMETERS)
    fields = ('qpos', 'qvel', 'time', 'qfrc_actuator',
              *(spec.name for spec in step.step_extension.declarations(sim._model)[0].state))
    sim.write(**inputs)
    previous = sim.read(*fields)
    sim.step(1)
    sim.reset()
    sim.write(**inputs)
    records = []
    for frame in frames:
        table = dict(links, active=frame['exchange_active'], attachment_face=frame['exchange_attachment_face'])
        step.update(sim, table)
        sim.write(cloth_seam_command=frame['cloth_seam_command'])
        entry = sim.read(*fields)
        for key, value in (previous | frame).items():
            assert entry[key].tobytes() == value.tobytes(), key
        expected, rules = reference(entry)
        sample = measure(sim, size, SEGMENTS)
        previous = sim.read(*fields)
        actual = {key: previous[key] for key in OUTPUTS}
        sample['checks'] = compare(actual, expected, rules, size)
        records.append((actual, expected, rules, sample))
    return records


@pytest.mark.parametrize('tick', range(8))
def test_chip_frame(replay, tick):
    actual, _, _, sample = replay[tick]
    missing = actual['exchange_active_id'] == -1
    for key in ('point_force', 'point_position', 'point_velocity', 'target_position', 'target_velocity'):
        assert not actual['exchange_' + key][missing].any()
    assert not actual['cloth_velocity'][actual['cloth_fixed']].any()
    assert not actual['cloth_external_force'][~actual['cloth_seam_active'][:, 0]].any()
    assert np.all(actual['exchange_active_id'][:, 1] >= 0)
    assert sample['wall_seconds'] >= sum(sample['execute_seconds']) > 0


def test_independent_events(replay):
    first, second = (record[0] for record in replay[:2])
    assert np.all(first['exchange_active_id'][:, 0] > 2**24)
    assert np.all(first['exchange_body'][:, 1] == first['exchange_body'][:, 2])
    released = second['exchange_active_id'][:, 0] < 0
    np.testing.assert_array_equal(released, second['cloth_seam_active'][:, 0])
    assert released[127] != released[128]
    assert np.all(np.linalg.norm(second['cloth_external_force'][released], axis=(1, 2)) > 0)


@pytest.mark.parametrize('field', ['exchange_point_force', 'cloth_seam_active', 'qfrc_actuator', 'cloth_total_force'])
def test_detect_bad_commit(replay, field):
    actual, expected, rules, _ = replay[1]
    wrong = actual[field].copy()
    released = actual['exchange_active_id'][:, 0] < 0
    if field == 'exchange_point_force':
        wrong[released, 0] = replay[0][0][field][released, 0]
    elif field == 'cloth_seam_active':
        wrong[released] = False
    elif field == 'qfrc_actuator':
        wrong += actual['qfrc_coupling']
    else:
        wrong += actual['exchange_node_force']
    with pytest.raises(ValueError, match=field):
        compare(actual | {field: wrong}, expected, rules, len(wrong))


def _check_scores(checks, expected, rules):
    assert checks.keys() == expected.keys() == rules.keys() == set(OUTPUTS)
    for name, score in checks.items():
        assert score['kind'] == rules[name]['kind']
        assert score['shape'] == list(expected[name].shape)
        assert score['dtype'] == str(expected[name].dtype)
        for key in ('actual_sha256', 'reference_sha256'):
            assert re.fullmatch('[0-9a-f]{64}', score[key]), name
        if score['kind'] == 'exact':
            assert score['mismatches'] == 0 and score['actual_sha256'] == score['reference_sha256'], name
        else:
            assert type(score['max_ratio']) in (int, float) and 0 <= score['max_ratio'] <= 1, name


def _check_level(level, case):
    from neuron_sim.coupling.cloth_rigid import cloth_rigid_resident as resident

    SEGMENTS = (resident.STEP.segment, 'cloth_rigid_boundary', 'resident_cloth_material', 'cloth_faces',
                'cloth_history', 'cloth_sums', 'cloth_nodes', 'resident_cloth_mask', 'cloth_rigid_exchange',
                'resident_cloth_commit', 'cloth_rigid_project')
    assert 'diagnostic_only' not in level
    allocations = level['warmup_allocations']
    assert all(type(allocations[key]) is int and allocations[key] > 0 for key in ('tensors', 'bytes'))
    assert len(level['frames']) == len(case['frames']) == 8, 'incomplete trajectory'
    fields = set(extension_case_runner._entry_fields(case))
    initial = case['initial'] | case['inputs'] | dict(time=np.zeros(case['nenv'], np.float32))
    expected, rules = reference(initial | case['frames'][0])
    history = {name: digest(value) for name, value in initial.items()}
    for sample, events in zip(level['frames'], case['frames'], strict=True):
        assert 'diagnostic_only' not in sample
        extension_case_runner.check_step(sample, case['nenv'], SEGMENTS)
        entry = sample['entry_sha256']
        assert entry.keys() == fields and all(re.fullmatch('[0-9a-f]{64}', value) for value in entry.values())
        history.update({name: digest(value) for name, value in events.items()})
        assert history.items() <= entry.items(), 'discontinuous frame entry'
        checks = sample['checks']
        _check_scores(checks, expected, rules)
        history.update({name: checks[name]['actual_sha256'] for name in fields & checks.keys()})
