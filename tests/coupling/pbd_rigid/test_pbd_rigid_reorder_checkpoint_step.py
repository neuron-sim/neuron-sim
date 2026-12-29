"""Integrated distance and attachment histories across a selective public checkpoint."""

from contextlib import nullcontext

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import launcher, step_extension
from neuron_sim.pbd.core import step_pbd
from neuron_sim.coupling.pbd_rigid import pbd_rigid_step as coupled
from neuron_sim.io.checkpoint.checkpoint_step_extension import restore_state, save_state
from neuron_sim.io.checkpoint.state_archive import STATE_FIELDS
from tests.support.cases import pbd_reaction_reference as ref
from tests.coupling.pbd_rigid.test_pbd_reaction_reference import Errors
from tests.coupling.pbd_rigid.test_pbd_rigid_step_behaviour import STEP, _links, _start
from tests.coupling.pbd_rigid.test_pbd_rigid_step_behaviour import compiled_steps as compiled_steps
from tests.coupling.pbd_rigid.test_pbd_rigid_step_behaviour import programs as programs


def _snapshot(sim):
    return sim.read(*STATE_FIELDS) | step_extension.read_state(sim)


def _equal_rows(actual, rows, expected, sources):
    assert actual.keys() == expected.keys()
    for name, values in actual.items():
        left, right = values[rows], expected[name][sources]
        assert left.shape == right.shape and left.dtype == right.dtype, name
        assert left.tobytes() == right.tobytes(), name


def _advance(sim, edges, body, frame, launched):
    from tests.support import kernel_contract_checks as _testing

    links = _links(body, 3 if frame != 1 else 0, 2)
    links['generation'].fill(0)
    mask = edges['constraint_valid'].copy()
    if frame == 1:
        links['constraint_valid'][::3, 0] = False
        links['generation'][2::3, 0] += 2**40
        mask[::2, 1] = False
    if frame == 2:
        links['link_id'][0] += 2**41
    coupled.set_links(sim, **links)
    step_pbd.set_activity(sim, distance=mask)
    before = coupled.read_state(sim)
    entry = sim.read('qpos', 'qvel', 'time')
    offset = len(launched) if launched is not None else 0
    with _testing.simulator_only() if launched is None else nullcontext():
        sim.step()
    steps = launcher.last_run()['steps']
    assert steps[-1]['segment'] == 'pbd_rigid_step'
    leaves = [item['kernel'] for item in steps[-1]['steps']]
    batches = (len(mask) + 127) // 128
    assert leaves.count('pbd_step_entry') == batches
    assert leaves.count('pbd_rigid_exchange_sweep') == 2 * batches
    assert leaves.count('coupling_wrench_merge') == batches
    if launched is not None:
        assert launched[offset:] == leaves
    after = sim.read('qpos', 'qvel', 'time', 'xfrc_applied')
    return before, entry, links, coupled.read_state(sim), after, dict(edges, constraint_valid=mask), body


def _distance(before, actual, edges, errors):
    nodes, current = before['nodes'], actual['nodes']
    ids = np.broadcast_to(edges['constraint_id'], nodes['distance_id'].shape)
    assert_array_equal(current['distance_id'], ids)
    assert_array_equal(current['distance_valid'], edges['constraint_valid'])
    matches = (ids[:, :, None] == nodes['distance_id'][:, None, :]) & nodes['history_valid'][:, None, :]
    keep = matches.any(-1) & edges['constraint_valid']
    source = matches.argmax(-1)
    seed = np.where(keep, np.take_along_axis(nodes['history_multiplier'], source, axis=1), 0).astype(float)
    # Half the force-preserving seed, over the most claimed rows at a movable node of the row (the seed moves
    # every row at once; see pbd_frame_history), as test_pbd_rigid_step_behaviour._verify.
    hits = np.zeros(edges['inv_mass'].shape)
    for slot, pair in enumerate(edges['endpoints']):
        hits[:, pair] += keep[:, slot, None]
    hits *= edges['valid'] & (edges['inv_mass'] > 0)
    seed *= .5 / np.maximum(hits[:, edges['endpoints']].max(axis=-1), 1)
    assert_array_equal(current['claimed_slot'], np.where(keep, source, -1))
    assert_array_equal(current['initial_multiplier'][~keep], 0)
    errors.check('distance seed', current['initial_multiplier'], seed)
    inputs = dict(edges, position=nodes['position'], velocity=nodes['velocity'])
    prior, target = list(ref.distance(inputs, seed))[-2:]
    valid = target['valid']
    assert_array_equal(current['history_valid'], valid)
    assert_array_equal(current['history_slot'], np.where(valid, np.arange(ids.shape[1]), -1))
    assert_array_equal(current['history_compliance'], np.where(valid, edges['compliance'], 0))
    assert_array_equal(current['history_multiplier'], current['distance_multiplier'])
    assert_array_equal(current['history_multiplier'][~valid], 0)
    change = current['distance_multiplier'] - prior['multiplier']
    errors.solve(target['coefficient'][valid, None, None], target['rhs'][valid, None],
                 change[valid, None], target['delta'][valid, None])
    errors.check('distance lambda', current['distance_multiplier'], target['multiplier'])
    errors.check('prediction', current['predicted_position'], target['predicted_position'])
    errors.check('distance position', actual['distance_position'], target['position'])


def _claims(before, actual, links):
    live = links['constraint_valid']
    order = links['link_nodes'].argsort(axis=1)
    canonical = dict(link_id=links['link_id'], generation=links['generation'], rigid_id=links['link_bodies'],
                     node_id=np.sort(links['link_nodes'], axis=1), local_anchor=links['local_anchor'],
                     compliance=links['compliance'], weights=np.take_along_axis(links['weights'], order[None], axis=2))
    matches = live[:, :, None] & before['old_valid'][:, None, :]
    for name, values in canonical.items():
        key = 'old_' + name
        expected = np.broadcast_to(values, actual[key].shape)
        assert_array_equal(actual[key], expected, err_msg=key)
        same = expected[:, :, None] == before[key][:, None, :]
        matches &= same.reshape(*matches.shape, -1).all(-1)
    assert (matches.sum(-1) <= 1).all()
    slots = np.where(matches.any(-1), matches.argmax(-1), -1)
    previous = np.einsum('eij,ejk->eik', matches, before['old_multiplier'])
    assert_array_equal(actual['claimed_slot'], slots, err_msg='attachment identity')
    assert_array_equal(actual['previous_multiplier'], previous, err_msg='attachment history')
    for name in ('old_valid', 'active', 'source_valid', 'point_valid'):
        assert_array_equal(actual[name], live, err_msg=name)
    assert_array_equal(actual['old_multiplier'], actual['multiplier'])
    assert_array_equal(actual['old_multiplier'][~live], 0)


def _verify(record):
    before, entry, links, actual, after, edges, body = record
    errors = Errors(np.float32)
    _distance(before, actual, edges, errors)
    _claims(before, actual, links)
    start, velocity = entry['qpos'].astype(float), entry['qvel'].astype(float)
    center, quat = start[:, None, :3], start[:, None, 3:]
    angle = ref.yaw(quat)
    errors.check('free position', actual['predicted_xpos'], center + STEP * velocity[:, None, :3])
    errors.check('free rotation', actual['predicted_xquat'], ref.quaternion(angle + STEP * velocity[:, None, 5]))
    lookup = {identity: index for index, identity in enumerate(body['node_id'])}
    bindings = np.array([[lookup[key] for key in row] for row in links['link_nodes']])
    assert_array_equal(links['link_bodies'], body['rigid_id'][body['body_id']])
    inputs = dict(body, **links, bindings=bindings, position=before['nodes']['position'],
                  predicted_position=actual['distance_position'], xpos=center, xquat=quat,
                  predicted_xpos=actual['predicted_xpos'], predicted_xquat=actual['predicted_xquat'])
    target = ref.exchange(inputs)
    used = np.broadcast_to(target['solved'][:, None], actual['no_response'].shape)
    assert_array_equal(actual['no_response'], ~used)
    assert_array_equal(actual['delta_multiplier'][~used], 0)
    errors.solve(target['system'][used], target['rhs'][used], actual['delta_multiplier'][used],
                 target['delta_multiplier'][used])
    for name in ('correction', 'translation', 'rotation', 'multiplier', 'multiplier_history', 'position',
                 'velocity', 'xpos', 'xquat', 'body_velocity', 'omega', 'material_anchor', 'rigid_anchor'):
        errors.check(name, actual[name], target[name])
    for name in ('position', 'velocity'):
        assert_array_equal(actual['nodes'][name], actual[name])
    assert_array_equal(after['time'], entry['time'] + STEP)
    assert_array_equal(after['xfrc_applied'], 0)
    errors.check('qpos', after['qpos'], np.concatenate((target['xpos'], target['xquat']), -1)[:, 0])
    errors.check('qvel', after['qvel'], np.concatenate((target['body_velocity'], target['omega']), -1)[:, 0])
    points = np.empty_like(target['translation'])
    origin = actual['predicted_xpos'][:, 0].astype(float)
    yaw = ref.yaw(actual['predicted_xquat'][:, 0])
    for sweep in range(body['iterations']):
        for slot, anchor in enumerate(links['local_anchor'].astype(float).swapaxes(0, 1)):
            index = slice(None), sweep, slot
            points[index] = origin + ref.arm_at(anchor, yaw)
            origin += target['translation'][index]
            yaw += target['rotation'][index][:, 2]
    errors.check('pre_anchor', actual['pre_anchor'], points)
    impulse = target['impulse'].sum((1, 2))[:, None]
    moment = np.cross(points - center[:, None], target['impulse']).sum((1, 2))[:, None]
    errors.check('body_impulse', actual['body_impulse'], impulse)
    errors.check('angular_impulse', actual['angular_impulse'], moment)
    errors.check('body_force', actual['body_force'], impulse / STEP)
    errors.check('body_torque', actual['body_torque'], moment / STEP)
    generalized = np.concatenate((impulse, ref.arm_at(moment, -angle)), -1)[:, 0] / STEP
    errors.check('qfrc_coupling', actual['qfrc_coupling'], generalized)


@pytest.fixture(scope='module')
def trajectories():
    return {}


@pytest.fixture(params=['nki', 'trn2'])
def backend(request):
    return request.param, request.getfixturevalue('compiled_steps') if request.param == 'trn2' else None


@pytest.fixture
def chain(backend, trajectories, tmp_path_factory, count):
    level, launched = backend
    key = level, count
    if key not in trajectories:
        source, edges, body = _start('sim', count, False, 2)
        first = _advance(source, edges, body, 0, launched)
        second = _advance(source, edges, body, 1, launched)
        path = tmp_path_factory.mktemp('joint') / 'joint.state'
        ids = 111 + 17 * np.arange(count)
        saved = _snapshot(source)
        save_state(source, path, env_ids=ids)
        uninterrupted = _advance(source, edges, body, 2, launched)
        order = np.arange(count)[::-1]
        selected = np.arange(count) % 4 != 3

        def restore():
            target, _, _ = _start('sim', count, False, 2)
            untouched = _snapshot(target)
            restore_state(target, path, env_ids=ids[order], selected=selected)
            restored = _snapshot(target)
            _equal_rows(restored, selected, saved, order[selected])
            _equal_rows(restored, ~selected, untouched, ~selected)
            return target

        target = restore()
        resumed = _advance(target, edges, body, 2, launched)
        _equal_rows(_snapshot(target), selected, _snapshot(source), order[selected])
        trajectories[key] = dict(initial=first, release=second, continuous=uninterrupted, restored=resumed,
                                 restore=restore)
    return trajectories[key]


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('stage', ['initial', 'release', 'continuous', 'restored'])
def test_step(chain, count, stage):
    _verify(chain[stage])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('count', [7])
@pytest.mark.parametrize('fault', ['attachment identity', 'correction', 'body_impulse'])
def test_reject_wrong_history_or_missing_side(chain, backend, count, fault, monkeypatch):
    from neuron_sim.runtime import conv as _conv

    target = chain['restore']()
    before, _, _, actual, _, edges, body = chain['restored']
    original = _conv.Kernel.simulate_batch
    row = 2
    assert before['old_valid'][row, 0] and np.any(before['old_multiplier'][row, 0])
    assert actual['claimed_slot'][row, 0] == -1

    def corrupt(kernel, *args):
        outputs = original(kernel, *args)
        if fault == 'attachment identity' and kernel.segment == 'pbd_rigid_exchange_recover':
            outputs[kernel.writes.index('claimed_slot')][row, 0, 0] = 0
            outputs[kernel.writes.index('previous_multiplier')][row, 0, 0] = before['old_multiplier'][row, 0]
        elif ((fault == 'correction' and kernel.segment == 'pbd_rigid_exchange_sweep')
              or (fault == 'body_impulse' and kernel.segment == 'coupling_wrench_merge')):
            values = outputs[kernel.writes.index(fault)]
            assert np.any(values[row])
            values[row] = 0
        return outputs

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', corrupt)
    record = _advance(target, edges, body, 2, backend[1])
    with pytest.raises(AssertionError, match=fault):
        _verify(record)
