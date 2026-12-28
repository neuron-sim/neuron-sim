"""sleep_state_write as a tool on the attached sleep advance, against the operator on the same bodies."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.solver.sleep.sleep_commit.reference import SleepState
from tests.solver.sleep.test_step_sleep_behaviour import DT
from tests.solver.wiring import _sleep_device
from tests.solver.wiring.test_sleep_mass_change import sleeping_sim

NAMES = ('xpos', 'xquat', 'qvel', 'qacc_warmstart', 'sleeping', 'quiet_time', 'fixed', 'edges', 'valid', 'qacc')


def test_sleep_state_write_tool():
    sim = sleeping_sim()
    solver = sim.solver('solver')
    before = solver.read(*NAMES)
    selected = np.zeros((2, 3, 3), bool)
    selected[0, 1, 0] = selected[1, 2, 2] = True
    pose = before['xpos'] + np.float32(1 / 4)
    twist = np.full((2, 3, 6), 1 / 8, np.float32)
    result = sim.tool('sleep_state_write', selected=selected, pose=pose, twist=twist)

    expected = ops.reference('sleep_state_write')(
        SleepState(before['xpos'], before['xquat'], before['qvel'], before['qacc_warmstart'], before['sleeping']),
        before['quiet_time'], ~before['fixed'], before['edges'], before['valid'],
        record_valid=np.ones((2, 3), bool), selected=selected, xpos=pose, xquat=before['xquat'], qvel=twist,
        qacc=before['qacc'], dt=DT)
    after = solver.read(*NAMES)
    assert_array_equal(result.applied, expected.applied, strict=True)
    assert_array_equal(result.wake, expected.wake, strict=True)
    for name in ('xpos', 'xquat', 'qvel', 'qacc_warmstart', 'sleeping'):
        assert_array_equal(after[name], getattr(expected.advanced, name), strict=True)
    assert_array_equal(after['quiet_time'], expected.quiet_time, strict=True)


@pytest.mark.simulator
def test_sleep_state_write_tool_on_simulator():
    """On the simulator the tool builds the sleep_state_write kernel and never calls its NumPy reference; the
    written bodies agree with the cpu Sim's (tests.solver.wiring._sleep_device)."""
    selected = np.zeros((2, 3, 3), bool)
    selected[0, 1, 0] = selected[1, 2, 2] = True

    def act(sim):
        pose = sim.solver('solver').read('xpos')['xpos'] + np.float32(1 / 4)
        return sim.tool('sleep_state_write', selected=selected, pose=pose, twist=np.full((2, 3, 6), 1 / 8, np.float32))

    def read(sim, result):
        return {**sim.solver('solver').read(*NAMES), 'applied': result.applied, 'wake': result.wake}

    results = _sleep_device.check(('sleep_state_write',), lambda device: sleeping_sim(device=device), act, read)
    assert results['sim']['applied'].any()
