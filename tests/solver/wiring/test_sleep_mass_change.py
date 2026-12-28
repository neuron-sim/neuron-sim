"""sleep_mass_change as a tool on the attached sleep advance, against the operator on the same bodies."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Options, Sleep
from tests.solver.sleep.test_step_sleep_behaviour import PARAMS, XML
from tests.solver.wiring import _sleep_device

NAMES = ('body_island', 'fixed', 'quiet_time', 'sleeping', 'xpos', 'xquat', 'qvel', 'inv_mass', 'inv_inertia')


def sleeping_sim(nenv=2, device='reference'):
    """Three sleep bodies per environment, the first two linked by one edge, stepped once without turning."""
    rng = np.random.default_rng(7)
    qvel = np.zeros((nenv, 3, 6), np.float32)
    qvel[..., :3] = rng.uniform(-1 / 64, 1 / 64, (nenv, 3, 3))
    inertia = np.broadcast_to(np.diag(np.array([1, 1 / 2, 1 / 4], np.float32)), (nenv, 3, 3, 3)).copy()
    initial = dict(
        xpos=rng.uniform(-1, 1, (nenv, 3, 3)).astype(np.float32),
        qvel=qvel,
        inv_mass=np.full((nenv, 3), 1 / 2, np.float32), inv_inertia=inertia,
        edges=np.broadcast_to(np.array([[0, 1]], np.int32), (nenv, 1, 2)).copy(),
        valid=np.ones((nenv, 1), bool))
    sim = Sim(XML, nenv, device, options=(Options(sleep=Sleep(nbody=3, nedge=1, initial=initial, **PARAMS)),))
    sim.step()
    return sim


def test_sleep_mass_change_tool():
    sim = sleeping_sim()
    solver = sim.solver('solver')
    before = solver.read(*NAMES)
    selected = np.zeros((2, 3), bool)
    selected[0, 0] = selected[1, 2] = True
    new_mass = np.full((2, 3), 4, np.float32)
    new_ipos = np.zeros((2, 3, 3), np.float32)
    new_ipos[0, 0] = [0, 1 / 2, 0]
    result = sim.tool('sleep_mass_change', selected=selected, new_mass=new_mass, new_ipos=new_ipos)

    moments = np.broadcast_to(np.array([1, 2, 4], np.float32), (2, 3, 3)).copy()
    expected = ops.reference('sleep_mass_change')(
        before['body_island'], ~before['fixed'], before['quiet_time'], before['sleeping'], before['xpos'],
        before['xquat'], before['qvel'][..., :3].copy(), before['qvel'][..., 3:].copy(), 1 / before['inv_mass'],
        np.zeros_like(before['xpos']), moments, selected=selected, new_mass=new_mass, new_ipos=new_ipos,
        new_inertia=moments, preserve_momentum=np.ones((2, 3), bool))
    after = solver.read(*NAMES)
    assert_array_equal(result.changed, expected.changed, strict=True)
    assert_array_equal(result.wake, expected.wake, strict=True)
    assert_array_equal(after['quiet_time'], expected.quiet_time, strict=True)
    assert_array_equal(after['sleeping'], expected.asleep, strict=True)
    assert_allclose(after['xpos'], expected.xpos, rtol=1e-6, atol=1e-7)
    assert_allclose(after['qvel'], np.concatenate((expected.velocity, expected.omega), axis=-1),
                    rtol=1e-5, atol=1e-7)
    assert_allclose(after['inv_mass'], 1 / expected.body_mass, rtol=1e-6)
    assert_allclose(after['inv_inertia'], np.linalg.inv(expected.inertia), rtol=1e-5, atol=1e-7)


@pytest.mark.simulator
def test_sleep_mass_change_tool_on_simulator():
    """On the simulator the tool builds the sleep_mass_change kernel and never calls its NumPy reference; the
    edited bodies agree with the cpu Sim's (tests.solver.wiring._sleep_device). The new principal moments meet the
    triangle inequality (the scene's current ones, 1, 2 and 4, do not), so both edits are applied."""
    selected = np.zeros((2, 3), bool)
    selected[0, 0] = selected[1, 2] = True
    new_ipos = np.zeros((2, 3, 3), np.float32)
    new_ipos[0, 0] = [0, 1 / 2, 0]

    def act(sim):
        return sim.tool('sleep_mass_change', selected=selected, new_mass=np.full((2, 3), 4, np.float32),
                        new_ipos=new_ipos, new_inertia=np.array([2, 2, 3], np.float32))

    def read(sim, result):
        return {**sim.solver('solver').read(*NAMES), 'changed': result.changed, 'wake': result.wake}

    results = _sleep_device.check(('sleep_mass_change',), lambda device: sleeping_sim(device=device), act, read)
    assert results['sim']['changed'].sum() == 2 and results['sim']['wake'][0, :2].all()
