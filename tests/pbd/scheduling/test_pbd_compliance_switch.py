"""Compare independent frame chains in both NKI and compiler-side simulation."""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.scheduling.pbd_compliance_switch.reference import DISABLE, KEEP_FORCE, RESET, pbd_compliance_switch
from neuron_sim.pbd.scheduling.pbd_compliance_switch.reference import pbd_compliance_switch as reference
from neuron_sim.pbd.scheduling.pbd_frame_history.reference import FrameHistory
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _check(actual, expected, dtype):
    reference = np.asarray(expected, dtype=np.float64)
    assert actual.shape == reference.shape and actual.dtype == dtype
    bound = 16 * np.finfo(dtype).eps * (1 + np.abs(reference))
    ratio = np.max(np.abs(actual.astype(float) - reference) / bound, initial=0)
    assert ratio <= 1


def _pair(dtype):
    position = np.array([[[0, 0, 0], [2, 0, 0]]], dtype)
    return dict(position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                inv_mass=np.array([[0, 1]], dtype), valid=np.ones((1, 2), bool), endpoints=np.array([[0, 1]]),
                constraint_valid=np.ones((1, 1), bool), rest_length=np.ones((1, 1), dtype),
                compliance=np.array([[.125]], dtype), constraint_id=np.array([17]), policy=np.array([[KEEP_FORCE]]))


@pytest.mark.parametrize('before,after', [(.5, .125), (.125, .5), (0, .125), (.5, 0), (0, 0)])
@pytest.mark.parametrize('policy', [KEEP_FORCE, RESET, DISABLE])
@pytest.mark.parametrize('left_weight', [0, .5])
def test_closed_form(dtype, before, after, policy, left_weight):
    data = _pair(dtype)
    data['policy'][:] = policy
    data['compliance'][:] = after
    data['inv_mass'][0, 0] = left_weight
    history = FrameHistory(dtype(.5), np.array([[17]]), np.array([[1, 0]]), np.ones((1, 1), dtype),
                           np.array([[before]], dtype), np.array([[True]]), np.array([[-.25]], dtype))
    result = pbd_compliance_switch(.25, **data, iterations=3, history=history)
    assert result.claimed_slot.item() == (0 if policy == KEEP_FORCE else -1)
    assert result.initial_multiplier.item() == (-.03125 if policy == KEEP_FORCE else 0)  # half of -.25 / 4
    assert result.history.valid.item() == (policy != DISABLE)
    assert history.compliance.item() == before and history.valid.item()
    assert result.history.compliance.item() == after
    total = 0 if policy == DISABLE else -1 / (1 + left_weight + 16 * after)
    displacement = np.array([[[-left_weight * total, 0, 0], [total, 0, 0]]])
    _check(result.history.multiplier, [[total]], dtype)
    _check(result.position, data['position'] + displacement, dtype)
    _check(result.velocity, displacement * 4, dtype)
    np.testing.assert_array_equal(result.predicted_position, data['position'], strict=True)
    if not left_weight or policy == DISABLE:
        fixed = data['inv_mass'] == 0 if policy != DISABLE else data['valid']
        assert result.position[fixed].tobytes() == data['position'][fixed].tobytes()
        assert not result.velocity[fixed].any()


def _scalar(data, duration, rounds, history):
    start = data['position'].astype(float)
    weights = data['inv_mass'].astype(float)
    moving = data['valid'] & (weights > 0)
    free = start + duration * (data['velocity'].astype(float) + duration * data['acceleration'].astype(float))
    predicted = np.where(moving[..., None], free, np.where(data['valid'][..., None], start, 0))
    points = predicted.copy()
    force = np.zeros_like(data['compliance'], dtype=float)
    initial = np.zeros_like(force)
    claimed = np.full(force.shape, -1, np.intp)
    solved = np.zeros(force.shape, bool)
    for env, nodes in enumerate(points):
        previous = {}
        if history is not None:
            for old in np.flatnonzero(history.valid[env]):
                key = (history.constraint_id[env, old], frozenset(history.endpoints[old]),
                       history.rest_length[env, old])
                # Half the force-preserving seed (see pbd_frame_history).
                previous[key] = old, float(history.multiplier[env, old]) / float(history.timestep)**2 / 2
        # Claims at the prediction; each seed then takes one over the largest number of claimed rows at its
        # movable nodes (the seed moves them all at once).
        hits = np.zeros(len(nodes))
        for slot, (left, right) in enumerate(data['endpoints']):
            key = (data['constraint_id'][env, slot], frozenset((left, right)), float(data['rest_length'][env, slot]))
            if (rounds and data['policy'][env, slot] == KEEP_FORCE and key in previous
                    and data['constraint_valid'][env, slot] and data['valid'][env, [left, right]].all()
                    and math.dist(nodes[left], nodes[right]) and weights[env, left] + weights[env, right]):
                claimed[env, slot] = previous[key][0]
                hits[[left, right]] += 1
        hits[~moving[env]] = 0
        for sweep in range(rounds + 1):
            for slot, (left, right) in enumerate(data['endpoints']):
                mode = data['policy'][env, slot]
                if (mode == DISABLE or not data['constraint_valid'][env, slot]
                        or not data['valid'][env, [left, right]].all()):
                    continue
                length = math.dist(nodes[left], nodes[right])
                weight = weights[env, left] + weights[env, right]
                if not length or not weight:
                    solved[env, slot] = False
                    continue
                rest = float(data['rest_length'][env, slot])
                if sweep == 0:
                    if claimed[env, slot] < 0:
                        continue
                    change = previous[(data['constraint_id'][env, slot], frozenset((left, right)), rest)][1]
                    change /= max(hits[left], hits[right], 1)
                    initial[env, slot] = duration**2 * change
                else:
                    solved[env, slot] = True
                    softness = float(data['compliance'][env, slot])
                    change = (rest - length - softness * force[env, slot]) / (weight * duration**2 + softness)
                force[env, slot] += change
                shift = (nodes[right] - nodes[left]) * (duration**2 * change / length)
                nodes[left] -= weights[env, left] * shift
                nodes[right] += weights[env, right] * shift
    speed = np.where(moving[..., None], (points - start) / duration, 0)
    return predicted, points, speed, claimed, initial, solved, np.where(solved, force * duration**2, 0)


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('rounds', [0, 1, 2, 4])
def test_shared_chain(dtype, count, rounds):
    rows = np.arange(count)
    position = np.tile(np.array([[0, 0, 0], [1.25, .25, 0], [2.5, 0, .25], [3.5, .5, 0]], dtype), (count, 1, 1))
    position[:, 1, 2] = rows / 512
    data = dict(position=position, velocity=np.full_like(position, .125), acceleration=np.full_like(position, -.25),
                inv_mass=np.tile(np.array([0, 1, .5, 2], dtype), (count, 1)), valid=np.ones((count, 4), bool),
                rest_length=np.ones((count, 3), dtype), constraint_valid=np.ones((count, 3), bool))
    history = None
    for frame, duration in enumerate((.5, .25, .5)):
        order = np.roll(np.arange(3), frame)
        pairs = np.array([[0, 1], [1, 2], [2, 3]])[order]
        data['endpoints'] = pairs[:, ::-1] if frame == 1 else pairs
        data['constraint_id'] = 10 * rows[:, None] + order
        data['compliance'] = np.tile(np.array([0, .125, .25], dtype), (count, 1))
        data['policy'] = np.full((count, 3), KEEP_FORCE)
        if frame == 1:
            data['policy'][rows % 4 == 1, 0] = RESET
            data['policy'][rows % 4 == 2, 1] = DISABLE
            data['constraint_valid'][rows % 4 == 3, 2] = False
            data['valid'][rows % 7 == 4, 3] = False
        else:
            data['valid'][:] = True
            data['constraint_valid'][:] = True
        expected = _scalar(data, duration, rounds, history)
        result = pbd_compliance_switch(duration, **data, iterations=rounds, history=history)
        history = result.history
        assert history.timestep == duration
        for name in ('endpoints', 'constraint_id', 'rest_length', 'compliance'):
            np.testing.assert_array_equal(getattr(history, name), data[name], strict=True)
        np.testing.assert_array_equal(result.claimed_slot, expected[3], strict=True)
        np.testing.assert_array_equal(history.valid, expected[5], strict=True)
        fixed = ~data['valid'] | (data['inv_mass'] == 0)
        for actual, ref in zip(result[:3], expected[:3], strict=True):
            _check(actual, ref, dtype)
            assert actual[fixed].tobytes() == ref[fixed].astype(dtype).tobytes()
        _check(result.initial_multiplier, expected[4], dtype)
        _check(history.multiplier, expected[6], dtype)
        assert not result.initial_multiplier[result.claimed_slot < 0].any()
        assert not history.multiplier[~history.valid].any()
        data.update(position=result.position, velocity=result.velocity)


@pytest.mark.parametrize('cause', ['id', 'rest', 'pair', 'fixed', 'coincident', 'invalid', 'disabled', 'reset'])
def test_lifetime(dtype, cause):
    data = _pair(dtype)
    first = pbd_compliance_switch(.5, **data, iterations=1)
    old = first.history
    assert old.multiplier.item() != 0
    if cause == 'id':
        data['constraint_id'][:] = 18
    elif cause == 'rest':
        data['rest_length'][:] = .5
    elif cause == 'pair':
        old = old._replace(endpoints=np.array([[0, 2]]))
    elif cause == 'fixed':
        data['inv_mass'][:] = 0
    elif cause == 'coincident':
        data['position'][:] = 0
    elif cause == 'invalid':
        data['valid'][0, 1] = False
    elif cause == 'disabled':
        data['policy'][:] = DISABLE
    else:
        data['policy'][:] = RESET
    second = pbd_compliance_switch(.5, **data, iterations=1, history=old)
    assert second.claimed_slot.item() == -1 and second.initial_multiplier.item() == 0
    active = cause in ('id', 'rest', 'pair', 'reset')
    assert second.history.valid.item() == active
    assert (second.history.multiplier.item() != 0) == active
    third = pbd_compliance_switch(.25, **_pair(dtype), iterations=1, history=second.history)
    assert third.claimed_slot.item() == (0 if cause in ('pair', 'reset') else -1)
    assert third.history.valid.item()


def test_disabled_free_motion_and_restart(dtype):
    data = _pair(dtype)
    old = pbd_compliance_switch(.5, **data, iterations=1).history
    data['policy'][:] = DISABLE
    data['velocity'][:] = 1
    data['acceleration'][:] = 2
    data['compliance'][:] = np.nan
    free = pbd_compliance_switch(.5, **data, iterations=2, history=old)
    np.testing.assert_array_equal(free.position, [[[0, 0, 0], [3, 1, 1]]])
    np.testing.assert_array_equal(free.velocity, [[[0, 0, 0], [2, 2, 2]]])
    assert not free.history.valid.item() and free.history.multiplier.item() == 0
    data.update(position=free.position, velocity=free.velocity)
    data['policy'][:] = KEEP_FORCE
    data['compliance'][:] = 0
    restarted = pbd_compliance_switch(.25, **data, iterations=1, history=free.history)
    assert restarted.claimed_slot.item() == -1 and restarted.initial_multiplier.item() == 0
    assert restarted.history.valid.item()
    _check(np.linalg.norm(restarted.position[:, 1], axis=1), [1], dtype)


@pytest.mark.parametrize('policy', [np.array([[3]]), np.array([[-1]]), np.array([[True]]), np.array([0])])
def test_invalid_policy(dtype, policy):
    data = _pair(dtype)
    data['policy'] = policy
    with pytest.raises(ValueError, match='policies'):
        pbd_compliance_switch(.5, **data, iterations=1)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, monkeypatch, tmp_path):
    from neuron_sim.pbd.scheduling.pbd_compliance_switch import kernel as switch

    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        helper = compiled.namespace()
    simulate = switch.conv.Kernel.simulate_batch
    calls = []

    def execute(kernel, *args):
        assert kernel.sbuf_peak <= 212984
        calls.append(kernel.segment)
        if request.param == 'trn2':
            folder = tmp_path / str(len(calls))
            folder.mkdir()
            neff, outputs = helper['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                   simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        else:
            outputs = simulate(kernel, *args)
        assert outputs[3].dtype == outputs[5].dtype == np.int32
        assert ((outputs[5] == 0) | (outputs[5] == 1)).all()
        return outputs

    monkeypatch.setattr(switch.conv.Kernel, 'simulate_batch', execute)
    return calls


def _compare(actual, expected, fixed):
    for name in ('timestep', 'constraint_id', 'endpoints', 'rest_length', 'compliance', 'valid'):
        np.testing.assert_array_equal(getattr(actual.history, name), getattr(expected.history, name), strict=True)
    np.testing.assert_array_equal(actual.claimed_slot, expected.claimed_slot, strict=True)
    for name in ('predicted_position', 'position', 'velocity', 'initial_multiplier', 'multiplier'):
        if name == 'multiplier':
            result, ref = actual.history.multiplier, expected.history.multiplier
            silent = ~expected.history.valid
        else:
            result, ref = getattr(actual, name), getattr(expected, name)
            silent = expected.claimed_slot < 0 if name == 'initial_multiplier' else fixed
        assert result.dtype == ref.dtype == np.float32 and result.shape == ref.shape
        assert result[silent].tobytes() == ref[silent].tobytes()
        target = ref.astype(float)
        ratio = abs(result - target) / (16 * np.finfo(np.float32).eps * (abs(target) + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1, (name, worst, result[worst], ref[worst])


def _advance(solver, last, data):
    if last is None:
        return solver(**data)
    return solver(**dict(data, position=last.position, velocity=last.velocity), history=last.history)


@pytest.mark.parametrize('case,envs', [('harden', 1), ('soften', 7), ('reset', 7), ('restart', 1),
                                       ('mixed', 129), ('identity', 7), ('shared', 7), ('zero', 1)])
@pytest.mark.simulator
def test_frames(launch, case, envs):
    from neuron_sim.pbd.scheduling.pbd_compliance_switch import kernel as switch

    rows = np.arange(envs)
    position = np.zeros((envs, 3, 3), np.float32)
    position[:, 1, 0] = 1.5 + rows / 512
    position[:, 2] = [2.5, .75, -.25]
    velocity = np.zeros_like(position)
    acceleration = np.zeros_like(position)
    acceleration[:, 1, 0] = -.125
    mass = np.ones((envs, 3), np.float32)
    mass[:, 0] = 0
    pairs = np.array([[0, 1], [1, 2]] if case == 'shared' else [[0, 1]])
    shape = (envs, len(pairs))
    ids = 2**55 + rows[:, None] * 3 + np.arange(len(pairs))
    data = dict(position=position, velocity=velocity, acceleration=acceleration, inv_mass=mass,
                valid=np.ones_like(mass, bool), endpoints=pairs, constraint_id=ids,
                rest_length=np.ones(shape, np.float32), constraint_valid=np.ones(shape, bool),
                policy=np.full(shape, KEEP_FORCE), compliance=np.full(shape, .25, np.float32),
                iterations=2 if case == 'shared' else 1)
    if case == 'soften':
        data['compliance'].fill(0)
        data['constraint_id'] = ids[0]
    if case == 'shared':
        mass[:, 0] = .5
        velocity[:, 2, 2] = .125
    if case == 'mixed':
        position[5::9, 1] = 0
        acceleration[5::9, 1] = 0
    actual = expected = None
    always_fixed = mass == 0
    durations = [.5, .25, .375] if case in ('restart', 'mixed', 'reset') else [.5, .25]
    for frame, duration in enumerate(durations):
        data['timestep'] = duration
        if frame == 1:
            data['compliance'].fill(0 if case == 'harden' else .125)
            if case == 'reset':
                data['policy'].fill(RESET)
            elif case == 'restart':
                data['policy'].fill(DISABLE)
                data['compliance'].fill(np.nan)
            elif case == 'mixed':
                data['policy'][1::9] = RESET
                data['policy'][2::9] = DISABLE
                mass[3::9, 1] = 0
                data['valid'][4::9, 1] = False
                data['constraint_valid'][6::9] = False
                data['compliance'][7::9] = 0
                data['rest_length'][8::9] = .875
            elif case == 'identity':
                data['constraint_id'][::3] += 1
                data['rest_length'][1::3] = .75
                data['endpoints'] = pairs[:, ::-1]
            elif case == 'shared':
                data['endpoints'] = pairs[::-1, ::-1]
                data['constraint_id'] = ids[:, ::-1]
            elif case == 'zero':
                data['iterations'] = 0
        if frame == 2:
            data['policy'].fill(KEEP_FORCE)
            data['valid'].fill(True)
            data['constraint_valid'].fill(True)
            data['compliance'].fill(.0625)
            mass[:, 1] = 1
        local = _advance(reference, actual, data)
        expected = _advance(reference, expected, data)
        actual = _advance(switch.pbd_compliance_switch, actual, data)
        fixed = ~data['valid'] | (mass == 0)
        _compare(actual, local, fixed)
        always_fixed &= fixed
        _compare(actual, expected, always_fixed)
        if frame == 1 and case in ('harden', 'soften', 'shared'):
            assert (actual.initial_multiplier != 0).all()
        if frame == 2 and case in ('restart', 'reset'):
            assert (actual.claimed_slot == (-1 if case == 'restart' else 0)).all()
    assert launch == ['pbd_compliance_switch'] * (len(durations) * ((envs + 127) // 128))
