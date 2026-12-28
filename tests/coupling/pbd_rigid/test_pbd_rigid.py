"""Closed-form replay and fault probes for the shared-endpoint sequence."""

from collections import defaultdict
from importlib import import_module

import numpy as np
import pytest

from tests.support.cases import pbd_rigid_sequence as sequence
from tests.support.cases import pbd_reaction_reference as analytic
from tests.support.extension_case_runner import EPS, compare


def _identities(edges, joint):
    nodes = joint['node_id'][joint['bindings']]
    order = nodes.argsort(axis=1)
    shape = joint['constraint_valid'].shape
    return dict(distance_id=np.broadcast_to(edges['constraint_id'], shape),
                source_id=joint['generation'] * 84 + joint['link_id'], source_valid=joint['constraint_valid'],
                node_id=np.broadcast_to(np.sort(nodes), (*shape, 2)),
                rigid_id=np.broadcast_to(joint['rigid_id'][joint['body_id']], shape),
                link_id=np.broadcast_to(joint['link_id'], shape), generation=joint['generation'],
                weights=np.take_along_axis(joint['weights'], order[None], axis=2),
                local_anchor=joint['local_anchor'], compliance=joint['compliance'],
                active=joint['constraint_valid'], distance_valid=edges['constraint_valid'])


def _recover(ledger, meta, edges, reset, selected, last, old_compliance):
    slots = np.full(meta['active'].shape, -1, int)
    distance = slots.copy()
    seed = np.zeros_like(slots, float)
    previous = np.zeros((*slots.shape, 3))
    for env in np.flatnonzero(selected):
        old = {} if reset[env] else ledger[env]
        ledger[env] = {}
        for slot in np.flatnonzero(meta['active'][env]):
            key = env, slot
            link = (meta['link_id'][key], meta['generation'][key], meta['rigid_id'][key],
                    tuple(zip(meta['node_id'][key], meta['weights'][key], strict=True)),
                    tuple(meta['local_anchor'][key]), meta['compliance'][key])
            edge = (meta['distance_id'][key], tuple(sorted(edges['endpoints'][slot])), edges['rest_length'][key])
            if link in old:
                slots[key] = old[link]
                previous[key] = last['multiplier'][env, old[link]]
            if edge in old:
                distance[key] = old[edge]
                source = env, old[edge]
                ratio = float(old_compliance[source]) / edges['compliance'][key].item()
                seed[key] = last['distance_multiplier'][source].item() * ratio
            ledger[env][link] = ledger[env][edge] = slot
    # Half the force-preserving seed, over the most claimed rows at a movable node of the row (the seed moves
    # every row at once; see pbd_frame_history).
    hits = np.zeros(edges['inv_mass'].shape)
    for slot, pair in enumerate(edges['endpoints']):
        hits[:, pair] += (distance[:, slot] >= 0)[:, None]
    hits *= edges['valid'] & (edges['inv_mass'] > 0)
    seed *= .5 / np.maximum(hits[:, edges['endpoints']].max(axis=-1), 1)
    old_compliance[selected] = edges['compliance'][selected]
    return dict(distance_slot=distance, distance_seed=seed, claimed_slot=slots, previous_multiplier=previous)


def _closed_form(state, edges, joint, seed):
    step = float(edges['timestep'])
    edges = dict(edges, position=state['position'], velocity=state['velocity'])
    sweeps = list(analytic.distance(edges, seed))
    angle = analytic.yaw(state['xquat']) + step * state['omega'][..., 2].astype(float)
    center = state['xpos'].astype(float) + step * state['body_velocity'].astype(float)
    body = analytic.exchange(dict(joint, position=state['position'], predicted_position=sweeps[-1]['position'],
                                  xpos=state['xpos'], xquat=state['xquat'], predicted_xpos=center,
                                  predicted_xquat=analytic.quaternion(angle)))
    valid = joint['constraint_valid'][..., None]
    velocity = body['body_velocity'] + np.cross(body['omega'], body['rigid_anchor'] - body['xpos'])
    shifts = body['translation'].reshape(len(center), -1, 3)
    before = center - state['xpos'] + shifts.cumsum(1) - shifts
    moment = body['angular_impulse'] + np.cross(before.reshape(body['impulse'].shape), body['impulse'])
    linear = body['impulse'].sum(1)
    angular = moment.sum(1)
    total = linear.sum(1, keepdims=True)
    torque = angular.sum(1, keepdims=True)
    expected = {name: body[name] for name in (*sequence.STATE, 'multiplier', 'multiplier_history',
                                              'delta_multiplier', 'material_anchor')}
    expected.update(distance_multiplier=sweeps[-1]['multiplier'], point_position=body['rigid_anchor'],
                    point_velocity=np.where(valid, velocity, 0), link_impulse=linear, link_angular_impulse=angular,
                    body_impulse=total, angular_impulse=torque, xfrc_applied=np.concatenate((total, torque), -1) / step)
    return expected, sweeps, body


def _measure(peaks, name, error, scale, enforce=True):
    ratio = float(np.max(abs(error) / (EPS * scale), initial=0))
    assert np.isfinite(ratio), name
    peaks[name] = max(peaks[name], ratio)
    if enforce:
        assert ratio <= 1, (name, ratio)


def _solve(peaks, matrix, rhs, actual, expected, rounds):
    if not len(matrix):
        return
    condition = np.linalg.cond(matrix, np.inf)
    peaks['condition'] = max(peaks['condition'], float(condition.max()))
    terms = matrix * actual[:, None, :]
    _measure(peaks, 'residual', terms.sum(-1) - rhs, rounds * (abs(terms).sum(-1) + abs(rhs) + 1))
    _measure(peaks, 'forward', actual - expected, rounds * condition[:, None] * (abs(expected) + 1))


def _check(data, trace, independent=False):
    peaks = defaultdict(float)
    nenv = len(data['position'])
    ledger = [{} for _ in range(nenv)]
    old_compliance = np.zeros_like(data['compliance'])
    previous = None
    for frame, order in enumerate(sequence.ORDER):
        got = {name: value[:, frame] for name, value in trace.items()}
        selected = data['selected'][:, frame].astype(bool)
        reset = data['reset'][:, frame].astype(bool)
        edges, joint = sequence.topology(data, frame)
        meta = _identities(edges, joint)
        np.testing.assert_array_equal(meta['link_id'][0], np.array([83, 59])[list(order)])
        claims = _recover(ledger, meta, edges, reset, selected, previous, old_compliance)
        state = {name: data[name].astype(float) for name in sequence.STATE}
        if previous is not None:
            for name in state:
                state[name][~reset] = previous[name][~reset]
        expected, sweeps, body = _closed_form(state, edges, joint, claims['distance_seed'])
        expected.update(meta, **claims)
        live = selected[:, None] & meta['active']
        if not independent:
            for sweep in range(joint['iterations']):
                _solve(peaks, body['system'][:, sweep][live], body['rhs'][:, sweep][live],
                       got['delta_multiplier'][:, sweep][live], body['delta_multiplier'][:, sweep][live], sweep + 1)
            coeff = sweeps[-1]['coefficient'][live]
            rhs = sweeps[-1]['rhs'][live] + coeff * sweeps[-2]['multiplier'][live]
            _solve(peaks, coeff[:, None, None], rhs[:, None], got['distance_multiplier'][live, None],
                   expected['distance_multiplier'][live, None], edges['iterations'])
        for name, want in expected.items():
            actual = got[name]
            if previous is not None:
                if not independent:
                    assert actual[~selected].tobytes() == previous[name][~selected].tobytes(), name
                want = expected[name] = want.copy()
                want[~selected] = previous[name][~selected]
            if name in meta or name in ('claimed_slot', 'distance_slot'):
                assert actual.tobytes() == want.tobytes(), name
            elif name == 'previous_multiplier' and not independent:
                assert actual.tobytes() == want.astype(np.float32).tobytes(), name
            else:
                scale = abs(want) + 1
                if name in ('body_impulse', 'angular_impulse'):
                    source = 'link_impulse' if name == 'body_impulse' else 'link_angular_impulse'
                    scale = abs(expected[source]).sum(1, keepdims=True) + 1
                _measure(peaks, 'trajectory' if independent else name, actual.astype(float) - want, scale,
                         enforce=not independent)
        for name in ('multiplier', 'distance_multiplier', 'distance_seed', 'point_position', 'point_velocity',
                     'link_impulse', 'link_angular_impulse', 'material_anchor'):
            assert not got[name][selected[:, None] & ~meta['active']].any(), name
        for name in ('multiplier_history', 'delta_multiplier'):
            assert not got[name].swapaxes(1, 2)[selected[:, None] & ~meta['active']].any(), name
        for name in ('body_impulse', 'angular_impulse', 'xfrc_applied'):
            assert not got[name][selected & ~meta['active'].any(1)].any(), name
        previous = expected if independent else got
    return peaks


@pytest.mark.parametrize('nenv', [1, 7, 128, 129])
@pytest.mark.parametrize('seed', [0, 943])
def test_continuous_replay(nenv, seed):
    data = sequence.inputs(nenv, seed)
    trace, rules = sequence.reference(data)
    assert set(trace) == set(rules) == set(sequence.OUTPUTS)
    assert all(value.dtype == np.float32 for value in trace.values() if value.dtype.kind == 'f')
    _check(data, trace)
    _check(data, trace, independent=True)


def test_case_runner_contract_and_batch_permutation():
    module = import_module('tests.support.cases.pbd_rigid_sequence')
    cases = list(module.cases('pbd_rigid', 127))
    assert {case['nenv'] for case in cases} == {128, 129}
    assert len({case['name'] for case in cases}) == len(cases)
    for case in cases:
        assert case['capability'] == 'pbd_rigid' and case['segments'] and not case.get('extensions')
        data = case['inputs']
        assert all(value.dtype == np.float32 for value in data.values())
        expected, rules = case['reference'](data)
        order = np.random.default_rng(99).permutation(case['nenv'])
        shuffled, _ = case['reference']({name: value[order] for name, value in data.items()})
        restored = {name: value[order.argsort()] for name, value in shuffled.items()}
        assert set(case['outputs']) == compare(restored, expected, rules, case['nenv']).keys()


def test_suspend_disconnect_rebuild_and_reset():
    trace, _ = sequence.reference(sequence.inputs(129, 42))
    assert np.all(np.linalg.norm(trace['multiplier'][:, 1], axis=-1) > 0)
    assert np.all(np.linalg.norm(trace['xfrc_applied'][:, 1], axis=-1) > 0)
    np.testing.assert_array_equal(trace['claimed_slot'][:, 1], np.tile([1, 0], (129, 1)))
    np.testing.assert_array_equal(trace['claimed_slot'][:4, 3], [[1, -1], [1, 0], [-1, 0], [-1, -1]])
    np.testing.assert_array_equal(trace['distance_slot'][:4, 3], [[1, -1], [1, 0], [1, 0], [-1, -1]])
    assert (trace['claimed_slot'][::3, 4] == -1).all()
    assert (trace['distance_slot'][::3, 4] == -1).all()
    assert not trace['xfrc_applied'][3::4, 2].any()
    assert (trace['claimed_slot'][:, 5] == [1, 0]).all()


@pytest.mark.parametrize('fault', ['previous_multiplier', 'body_impulse', 'point_velocity', 'xfrc_applied'])
def test_reject_corrupt_commit(fault):
    data = sequence.inputs(7, 19)
    trace, _ = sequence.reference(data)
    if fault == 'previous_multiplier':
        trace[fault][:, 1] = trace['multiplier'][:, 0]
    elif fault == 'body_impulse':
        trace[fault][:, 1, 0] += trace['link_impulse'][:, 1, 0]
    elif fault == 'point_velocity':
        trace[fault][1, 2] = 0
    else:
        trace[fault][:, 1] = trace[fault][:, 0]
    with pytest.raises(AssertionError, match=fault):
        _check(data, trace)
