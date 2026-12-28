"""loop_sleep_transition with Sleep(joints=...): the sleep advance against the operator on the same state."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.sim import Sim
from neuron_sim.solver.sleep import step_sleep
from neuron_sim.solver.sleep.sleep_step.static import BINDING as PORTS
from neuron_sim.solver.solver import Options, Sleep, SleepJoints
from tests.solver.sleep.test_step_sleep_behaviour import PARAMS, XML
from tests.solver.wiring import _sleep_device
from tests.solver.wiring.test_sleep_hysteresis import bodies, snapshot

JOINTS = SleepJoints(joint_id=[0, 1], body_id=[[0, 1], [1, 2]], resident=[True, False])


def test_loop_sleep_transition_switchable_joint():
    sim = Sim(XML, 2, 'reference', options=(Options(sleep=Sleep(nbody=3, nedge=2, initial=bodies(), joints=JOINTS,
                                                           **PARAMS)),))
    enabled = np.zeros((2, 2), bool)
    enabled[1, 1] = True
    for frame in range(3):
        if frame == 1:
            sim.solver('solver').write(joint_enabled=enabled)
        entry = snapshot(sim)
        expected = ops.reference('loop_sleep_transition')(
            step_sleep._config(sim._model), entry, JOINTS.joint_id, JOINTS.body_id, JOINTS.resident,
            entry.joint_enabled)
        sim.step()
        actual = step_sleep.read(sim)
        for name in PORTS.writes:
            assert_array_equal(actual[name], getattr(expected.data, name), err_msg=name)
        assert_array_equal(actual['joint_island'], expected.joint_island)
        assert_array_equal(actual['joint_active'], expected.joint_active)
        assert_array_equal(actual['loop_active'], expected.loop_active)
    assert actual['body_island'][1, 2] == actual['body_island'][1, 1]
    assert actual['body_island'][0, 2] != actual['body_island'][0, 1]


def test_loop_sleep_transition_options_are_checked():
    with pytest.raises(ValueError, match='distinct joint ids'):
        Sleep(nbody=3, nedge=1, joints=JOINTS, **PARAMS)
    with pytest.raises(ValueError, match='edges and valid'):
        Sleep(nbody=3, nedge=2, joints=JOINTS, initial={'valid': np.ones((1, 2), bool)}, **PARAMS)


@pytest.mark.simulator
def test_loop_sleep_transition_on_simulator():
    """The transition builds the loop_sleep_transition kernel on the simulator and never calls its NumPy
    reference; the advance's state and joint outputs agree with the cpu Sim's after every step
    (tests.solver.wiring._sleep_device)."""
    def make(device):
        return Sim(XML, 2, device, options=(Options(sleep=Sleep(nbody=3, nedge=2, initial=bodies(), joints=JOINTS,
                                                                **PARAMS)),))

    def act(sim):
        enabled = np.zeros((2, 2), bool)
        enabled[1, 1] = True
        frames = []
        for frame in range(3):
            if frame == 1:
                sim.solver('solver').write(joint_enabled=enabled)
            sim.step()
            frames.append(step_sleep.read(sim))
        return frames

    def read(sim, frames):
        return {f'{name}_{index}': value for index, frame in enumerate(frames) for name, value in frame.items()}

    # the kernel entry builds through _kernel (build takes the joint declarations, the entry its graph)
    results = _sleep_device.check((('loop_sleep_transition', '_kernel'),), make, act, read)
    island = results['sim']['body_island_2']
    assert island[1, 2] == island[1, 1] and island[0, 2] != island[0, 1]
