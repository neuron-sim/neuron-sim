"""sleep_reset_history as a tool on the attached sleep advance, against the operator on the same bodies."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.runtime.flags import bit
from neuron_sim.solver.sleep.sleep_commit.reference import SleepState
from tests.solver.wiring import _sleep_device
from tests.solver.wiring.test_sleep_mass_change import sleeping_sim

NAMES = ('xpos', 'xquat', 'qvel', 'qacc_warmstart', 'sleeping', 'body_island', 'quiet_time', 'wake_request',
         'edges', 'valid', 'flags')


def test_sleep_reset_history_tool():
    sim = sleeping_sim()
    solver = sim.solver('solver')
    before = solver.read(*NAMES)
    body_reset = np.zeros((2, 3), bool)
    body_reset[1, 2] = True
    target_xpos = before['xpos'] + np.float32(1)
    result = sim.tool('sleep_reset_history', env_ids=[0], body_reset=body_reset, target_xpos=target_xpos)

    state = SleepState(before['xpos'], before['xquat'], before['qvel'], before['qacc_warmstart'], before['sleeping'])
    target = state._replace(xpos=target_xpos)
    expected = ops.reference('sleep_reset_history')(
        state, target, before['body_island'], before['quiet_time'], before['wake_request'], before['edges'],
        before['valid'], env_reset=np.array([True, False]), body_reset=body_reset,
        frozen=(before['flags'] & (1 << bit('BAD_STATE'))) != 0)
    after = solver.read(*NAMES)
    assert_array_equal(result.affected, expected.affected, strict=True)
    for name in ('xpos', 'xquat', 'qvel', 'qacc_warmstart', 'sleeping'):
        assert_array_equal(after[name], getattr(expected.state, name), strict=True)
    assert_array_equal(after['body_island'], expected.body_island.astype(np.int32), strict=True)
    assert_array_equal(after['quiet_time'], expected.quiet_time, strict=True)
    assert_array_equal(after['wake_request'], expected.wake, strict=True)


@pytest.mark.simulator
def test_sleep_reset_history_tool_on_simulator():
    """On the simulator the tool builds the sleep_reset_history kernel (state, target and edges packed into its
    ports) and never calls its NumPy reference; the committed history agrees with the cpu Sim's
    (tests.solver.wiring._sleep_device)."""
    body_reset = np.zeros((2, 3), bool)
    body_reset[1, 2] = True

    def act(sim):
        target_xpos = sim.solver('solver').read('xpos')['xpos'] + np.float32(1)
        return sim.tool('sleep_reset_history', env_ids=[0], body_reset=body_reset, target_xpos=target_xpos)

    def read(sim, result):
        return {**sim.solver('solver').read(*NAMES), 'affected': result.affected}

    results = _sleep_device.check(('sleep_reset_history',), lambda device: sleeping_sim(device=device), act, read)
    assert results['sim']['affected'][0].all() and results['sim']['affected'][1, 2]
