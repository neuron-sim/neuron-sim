"""group_observation_stats as a query: per-group running statistics of the sensordata frame."""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.sensors.wiring.test_observation_stats import SCENE, frame, same, stepped


def test_group_observation_stats_merges_the_sensor_frame_per_group():
    sim = stepped(nenv=4)
    groups = np.array([0, 1, 0, 1])
    reference = ops.reference('group_observation_stats')
    first = sim.query('group_observation_stats', group_ids=groups)
    shape = (2, frame(sim).shape[1])
    zero = np.zeros(shape, np.float32)
    same(first, reference(frame(sim), groups, np.zeros(shape, np.int64), zero, zero))
    sim.step()
    reset = np.array([1])
    second = sim.query('group_observation_stats', group_ids=groups, count=first.count, mean=first.mean,
                       m2=first.m2, reset_ids=reset)
    same(second, reference(frame(sim), groups, first.count, first.mean, first.m2, reset_ids=reset))
    assert (second.count[0] == 4).all() and (second.count[1] == 2).all()


def test_group_observation_stats_declared_group_count():
    sim = stepped(nenv=2)
    groups = np.array([0, 0])
    result = sim.query('group_observation_stats', group_ids=groups, ngroup=3)
    assert result.count.shape == (3, frame(sim).shape[1])
    assert (result.count[1:] == 0).all()


@pytest.mark.simulator
def test_group_observation_stats_query_on_simulator():
    """On a simulator Sim the query builds the operator's kernel (one per frame width, group count, channel count
    and clip) and launches it once per frame, never the NumPy reference; on cpu it runs the reference and builds
    nothing. Three frames of five swinging arms in three groups, the statistics carried, with a masked reading,
    a frozen group, a reset group and a clip: counts, validity and bad rows equal the reference's, the other fields
    are within 16 float32 eps of 1 + |value|, the bound of the kernel test
    (tests/sensors/observation/test_group_observation_stats.py, _check)."""
    from neuron_sim.sensors.wiring import group_observation_stats as glue
    from tests.sensors.wiring.test_actuator_work_view import counted, within

    groups = np.array([0, 1, 0, 2, 1])
    start = np.stack((np.linspace(-.6, .6, 5), np.linspace(0, 1, 5)), axis=1).astype(np.float32)
    for device in ('sim', 'reference'):
        glue._kernel.cache_clear()
        sim = Sim(SCENE, 5, device)
        sim.reset(qpos=start)
        sim.step()
        build, numpy = counted('group_observation_stats')
        frames, state = [], {}
        with build as built, numpy as called:
            for step in range(3):
                obs = frame(sim)
                mask = np.ones(obs.shape, bool)
                mask[1, 0] = False
                options = dict(mask=mask, frozen=np.array([False, step == 1, False]),
                               reset_ids=np.array([2] if step == 2 else [], np.intp), clip=2.5)
                result = sim.query('group_observation_stats', group_ids=groups, **state, **options)
                frames.append((obs, options, result))
                state = dict(count=result.count, mean=result.mean, m2=result.m2)
                sim.step()
        counts = built.call_count, called.call_count
        assert counts == ((1, 0) if device == 'sim' else (0, 3)), (device, counts)
        expected = None
        for obs, options, result in frames:
            previous = (np.zeros((3, obs.shape[1]), np.int64), *(np.zeros((3, obs.shape[1]), np.float32),) * 2)
            expected = ops.reference('group_observation_stats')(
                obs, groups, *(previous if expected is None else expected[:3]), **options)
            within(result, expected)
        assert np.all(expected.count[0] > 0) and np.any(expected.variance != 0)
