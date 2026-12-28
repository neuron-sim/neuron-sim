"""sleep_moving_frame as a before term with Sleep(supports=...): the rebuilt sleeper against the operator."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.sim import Sim
from neuron_sim.solver.sleep.sleep_commit.reference import SleepState
from neuron_sim.solver.solver import Options, Sleep
from tests.solver.sleep.test_step_sleep_behaviour import DT, PARAMS, XML
from tests.solver.wiring import _sleep_device

LIMITS = dict(linear_limit=10., angular_limit=10., acceleration_limit=1e3, angular_acceleration_limit=1e3)
OFFSET = np.array([0, 0, 1 / 2], np.float32)


def carried():
    """Body 0 asleep on support 0, which moves by 1/10 along x and turns by 1/8 about z; body 1 awake, unsupported."""
    xpos = np.zeros((1, 2, 3), np.float32)
    xpos[0, 0] = OFFSET
    xpos[0, 1] = [3, 0, 0]
    support_xpos = np.zeros((1, 1, 2, 3), np.float32)
    support_xpos[0, 0, 1, 0] = 1 / 10
    support_xquat = np.zeros((1, 1, 2, 4), np.float32)
    support_xquat[..., 0] = 1
    support_xquat[0, 0, 1] = [np.cos(1 / 16), 0, 0, np.sin(1 / 16)]
    return dict(xpos=xpos, support_xpos=support_xpos, support_xquat=support_xquat,
                # body 1 has no quiet time: with the full sleep_duration the step's sleep decision would put it to sleep
                sleeping=np.array([[True, False]]),
                quiet_time=np.array([[PARAMS['sleep_duration'], 0]], np.float32),
                body_island=np.array([[0, 1]], np.int32), inv_mass=np.ones((1, 2), np.float32),
                inv_inertia=np.broadcast_to(np.eye(3, dtype=np.float32), (1, 2, 3, 3)).copy())


def test_sleep_moving_frame_carries_sleeper():
    sleep = Sleep(nbody=2, nsupport=1, initial=carried(), supports=[0, -1], **PARAMS)
    sim = Sim(XML, 1, 'reference', options=(Options(sleep=sleep, terms=(ops.Use('sleep_moving_frame', **LIMITS),)),))
    solver = sim.solver('solver')
    before = solver.read('xpos', 'xquat', 'qvel', 'qacc_warmstart', 'sleeping', 'support_xpos', 'support_xquat')
    members = np.array([[0, 1]])[:, None, :] == np.arange(2)[None, :, None]
    local_quat = np.zeros((1, 2, 4), np.float32)
    local_quat[..., 0] = 1
    expected = ops.reference('sleep_moving_frame')(
        SleepState(before['xpos'], before['xquat'], before['qvel'], before['qacc_warmstart'], before['sleeping']),
        members, np.ones((1, 2), bool), np.array([[0, -1]], np.int32), np.array([[0, -1]], np.int32),
        before['support_xpos'], before['support_xquat'], np.zeros((1, 1, 6), np.float32),
        np.stack((OFFSET, np.zeros(3, np.float32)))[None], local_quat, np.zeros((1, 2, 6), np.float32),
        np.zeros((1, 2, 6), np.float32), np.float32(DT), **LIMITS)
    sim.step()
    after = solver.read('xpos', 'xquat', 'sleeping', 'frame_captured', 'frame_pose', 'frame_support_twist')
    assert not expected.wake.any()
    assert_allclose(after['xpos'][0, 0], expected.state.xpos[0, 0], rtol=1e-6, atol=1e-7)
    assert_allclose(after['xquat'][0, 0], expected.state.xquat[0, 0], rtol=1e-6, atol=1e-7)
    assert_array_equal(after['sleeping'], [[True, False]])
    assert_array_equal(after['frame_captured'], [[True, False]])
    assert_allclose(after['frame_pose'][0, 0, :3], OFFSET, atol=1e-7)
    assert_allclose(after['frame_support_twist'][0, 0, :3], [1 / 10 / DT, 0, 0], rtol=1e-5, atol=1e-6)
    assert_allclose(after['frame_support_twist'][0, 0, 3:], [0, 0, 1 / 8 / DT], rtol=1e-5, atol=1e-6)


def test_sleep_moving_frame_needs_supports():
    with pytest.raises(ValueError, match='sleep.supports'):
        Sim(XML, 1, 'reference', options=(Options(sleep=Sleep(nbody=1, **PARAMS),
                                             terms=(ops.Use('sleep_moving_frame', **LIMITS),)),))


@pytest.mark.simulator
def test_sleep_moving_frame_on_simulator():
    """On the simulator the term builds the sleep_moving_frame kernel and never calls its NumPy reference; the
    carried sleeper and the kept frames agree with the cpu Sim's (tests.solver.wiring._sleep_device)."""
    names = ('xpos', 'xquat', 'qvel', 'sleeping', 'wake_request', 'frame_previous', 'frame_pose', 'frame_twist',
             'frame_captured', 'frame_support_twist')

    def make(device):
        sleep = Sleep(nbody=2, nsupport=1, initial=carried(), supports=[0, -1], **PARAMS)
        return Sim(XML, 1, device, options=(Options(sleep=sleep, terms=(ops.Use('sleep_moving_frame', **LIMITS),)),))

    results = _sleep_device.check(('sleep_moving_frame',), make, lambda sim: sim.step(),
                                 lambda sim, _: sim.solver('solver').read(*names))
    assert results['sim']['frame_captured'][0, 0] and results['sim']['xpos'][0, 0, 0] > OFFSET[0]
