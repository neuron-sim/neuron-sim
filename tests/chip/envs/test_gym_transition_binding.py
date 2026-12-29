"""Continuous controls and separate GymBatch episode replay."""

import json
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from tests.support import fixtures as testing
from neuron_sim.envs import gym_batch
from neuron_sim.envs.gym_episode_events import EpisodeEnd, GymEpisodeEvents
from neuron_sim.envs.gym_transition_binding import GymTransitionBinding
from tests.support.cases import gym_sequence as sequence
from tests.support.extension_case_runner import digest, measure

pytestmark = pytest.mark.chip

TOLERANCES = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']


def cases(capability, seed):
    if capability != 'gymnasium':
        raise ValueError('expected gymnasium')
    for case in sequence.cases(capability, seed):
        frames = case.pop('frames')()
        case['frames'] = [dict(ctrl=frame.event) for frame in frames if isinstance(frame.event, np.ndarray)]
        yield case


def ratios(state, expected, segment):
    result = {}
    for name in ('qpos', 'qvel', 'time'):
        rule = TOLERANCES[segment]['*'][name]
        bound = rule['float32'] * (abs(expected[name].astype(float)) + rule['floor'])
        error = abs(state[name].astype(float) - expected[name])
        result[name] = dict(max_error=float(error.max()), max_ratio=float((error / bound).max()))
        assert result[name]['max_ratio'] <= 1, (segment, name, result)
    return result


def transfers(sim):
    report = sim.accounting()
    return dict(copies=report['copies'], bytes_in=report['totals']['bytes_in'], bytes_out=report['totals']['bytes_out'])


def measured_transition(batch, event, record):
    sim = batch.sim
    sim._recorder.reset()
    if isinstance(event, sequence.Reset):
        reset = sim.reset
        forward_reset_rows = gym_batch._forward_reset_rows

        def observed(*args, **kwargs):
            reset(*args, **kwargs)
            record['reset'] = sim.accounting()
            sim._recorder.reset()

        def forwarded(target, env_ids):
            forward_reset_rows(target, env_ids)
            record['forward'] = sim.accounting()
            sim._recorder.reset()

        with patch.object(sim, 'reset', observed), patch.object(gym_batch, '_forward_reset_rows', forwarded):
            result = batch.reset(event.ids, **event.overrides)
        ids = np.arange(batch.nenv) if event.ids is None else event.ids
        record['ids'] = ids.tolist()
        if len(ids):
            # Sim.reset writes the rows into the resident batch from the host; it launches no kernel.
            assert record['reset']['totals']['bytes_in'] > 0
            assert record['reset']['total_segments'] == 0
            # GymBatch then runs the reset rows forward on their own (Sim.forward with env_ids): on trainium the
            # rows are read, placed as a batch of their own, run forward on the chip, read back and written into
            # their rows.
            forward = record['forward']
            assert forward['totals']['bytes_out'] > 0 and forward['totals']['bytes_in'] > 0
            assert forward['total_segments'] == forward['device_segments'] > 0
        else:
            for stage in ('reset', 'forward'):
                assert not record[stage]['host_copies'] and not record[stage]['total_segments'], stage
    else:
        step = sim.step

        def measured(n=1):
            assert n == 1, n  # measure() below steps once
            record['action'] = transfers(sim)
            with patch.object(sim, 'step', step):
                record['physics'] = measure(sim, batch.nenv, ('actuation', 'integrate_euler'))

        with patch.object(sim, 'step', measured):
            result = batch.step(event.copy())
        assert record['action']['bytes_in'] >= event.nbytes and not record['action']['bytes_out']
    record['readback'] = transfers(sim)
    assert record['readback']['bytes_out'] and not record['readback']['bytes_in']
    return result


def replay(batch, seed):
    size = batch.nenv
    events = GymEpisodeEvents(size)
    binding = GymTransitionBinding(size, batch.action_width)
    pending = np.zeros(size, bool)
    elapsed = np.zeros(size, np.int64)
    records, history = [], []
    for frame in sequence.frames(size, seed):
        event = frame.event
        generation = events.generation
        record = dict(tick=frame.tick)
        records.append(record)
        reset = isinstance(event, sequence.Reset)
        if not reset:
            entry = batch.sim.read('qpos', 'qvel', 'time')
            tickets = binding.submit(event)
            expected, _ = sequence._physics_step(dict(**entry, ctrl=event))
            record['entry_sha256'] = {name: digest(value) for name, value in entry.items()}
        start = perf_counter()
        result = measured_transition(batch, event, record)
        record['interface_seconds'] = perf_counter() - start
        state = batch.sim.read(*sequence.FIELDS)
        record['step_c'] = ratios(state, frame.state, 'step')
        zeros = np.zeros(size, bool)
        explicit = zeros.copy()
        if reset:
            terminated = truncated = zeros
            if event.ids is not None:
                explicit[event.ids] = True
            settled = events.request_reset(generation, np.flatnonzero(explicit))
            committed = events.commit_reset(generation, np.flatnonzero(explicit))
            assert_array_equal(committed, explicit)
            assert not events.commit_reset(generation, event.ids).any()
            binding.reset(np.flatnonzero(committed))
        else:
            record['integrate_euler'] = ratios(state, expected, 'integrate_euler')
            binding.complete(tickets, state['ctrl'], completed=np.ones(size, bool))
            binding.publish(tickets, result)
            sequence.compare_frame(frame, binding.take(tickets), state, events.generation)
            assert_array_equal([ticket.episode for ticket in tickets], frame.episode)
            elapsed = frame.result[-1]['elapsed_steps']
            terminated, truncated = frame.result[2:4]
            settled = events.step(generation, result[-1]['elapsed_steps'], *result[2:4])
            assert settled.accepted.all()
        fresh = (terminated | truncated | explicit) & ~pending
        assert settled.ends == tuple(EpisodeEnd(row, generation[row], elapsed[row], terminated[row],
                                                truncated[row], explicit[row]) for row in np.flatnonzero(fresh))
        pending |= fresh
        assert_array_equal(settled.reset_ids, np.flatnonzero(pending))
        pending[explicit] = False
        record['first_ends'] = [end._asdict() for end in settled.ends]
        sample = frame, result, state, events.generation
        sequence.compare_frame(*sample)
        history.append(sample)
        arrays = dict(**state, observation=result[0], elapsed=result[-1]['elapsed_steps'], episode=events.generation)
        if not reset:
            arrays.update(reward=result[1], terminated=result[2], truncated=result[3])
        record['actual_sha256'] = {name: digest(value) for name, value in arrays.items()}
    for sample in history:
        sequence.compare_frame(*sample)
    return records


@pytest.fixture(scope='module', params=(128, 129))
def batch(request):
    env = sequence.rebuild(request.param, device='trn')
    env.step(np.zeros((env.nenv, env.action_width), np.float32))
    return env


@pytest.mark.parametrize('level', ('3', '4'))
def test_public_replay(batch, level, record_property):
    records = replay(batch, 0)
    steps = [item['physics'] for item in records if 'physics' in item]
    resets = {item['tick']: item['ids'] for item in records if 'ids' in item}
    assert len(steps) == 8 and len(resets) == 7
    if batch.nenv == 129:
        for tick, count in ((4, 65), (6, 96)):
            assert len(resets[tick]) == count and resets[tick][0] == 128 and np.all(np.diff(resets[tick]) < 0)
        assert not resets[5]
    ends = [end for item in records for end in item['first_ends']]
    assert any(end['explicit_reset'] for end in ends)
    assert len({(end['env_id'], end['generation']) for end in ends}) == len(ends)
    record_property('gym_batch', json.dumps(dict(level=level, nenv=batch.nenv, frames=records), allow_nan=False))


def test_swapped_actions(batch):
    initial, frame, *_ = sequence.frames(batch.nenv, 0)
    batch.reset(**initial.event.overrides)
    ctrl = frame.event.copy()
    ctrl[[0, -1]] = ctrl[[-1, 0]]
    result = batch.step(ctrl)
    state = batch.sim.read(*sequence.FIELDS)
    with pytest.raises(AssertionError, match='action'):
        sequence.compare_frame(frame, result, state, frame.episode)
    with pytest.raises(AssertionError):
        ratios(state, frame.state, 'step')
