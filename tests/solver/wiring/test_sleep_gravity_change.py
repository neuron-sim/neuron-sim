"""sleep_gravity_change as a before term with Sleep(gravity=True): a new field wakes islands, against the operator."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.sim import Sim
from neuron_sim.solver.sleep.sleep_commit.reference import SleepState
from neuron_sim.solver.solver import Options, Sleep
from tests.solver.sleep.test_step_sleep_behaviour import PARAMS, XML
from tests.solver.wiring import _sleep_device


def asleep():
    """Body 0 fixed; bodies 1 and 2 asleep, each its own island, masses 2 and 4."""
    return dict(fixed=np.array([[True, False, False]]), sleeping=np.array([[False, True, True]]),
                quiet_time=np.full((1, 3), PARAMS['sleep_duration'], np.float32),
                body_island=np.array([[-1, 0, 1]], np.int32), inv_mass=np.array([[0, 1 / 2, 1 / 4]], np.float32))


def test_sleep_gravity_change_wakes_on_new_field():
    sleep = Sleep(nbody=3, gravity=True, initial=asleep(), **PARAMS)
    sim = Sim(XML, 1, 'reference', options=(Options(sleep=sleep, terms=('sleep_gravity_change',)),))
    solver = sim.solver('solver')
    assert_array_equal(solver.read('gravity')['gravity'], [[0, 0, 0]])
    sim.step()
    assert_array_equal(solver.read('sleeping')['sleeping'], [[False, True, True]])

    solver.write(gravity=np.array([[0, 0, -8]], np.float32))
    state = solver.read('xpos', 'xquat', 'qvel', 'qacc_warmstart', 'sleeping', 'quiet_time', 'body_island', 'edges',
                        'valid', 'inv_mass', 'fixed', 'gravity', 'previous_gravity')
    expected = ops.reference('sleep_gravity_change')(
        SleepState(state['xpos'], state['xquat'], state['qvel'], state['qacc_warmstart'], state['sleeping']),
        state['quiet_time'], state['body_island'], state['edges'], state['valid'],
        np.array([[0, 2, 4]], np.float32), state['previous_gravity'], state['gravity'], fixed=state['fixed'])
    assert_array_equal(expected.wake, [[False, True, True]])
    sim.step()
    after = solver.read('sleeping', 'previous_gravity', 'load')
    assert_array_equal(after['sleeping'], [[False, False, False]])
    assert_array_equal(after['previous_gravity'], [[0, 0, -8]])
    assert_allclose(after['load'], expected.load)
    assert_allclose(after['load'][0, 1:, 2], [-16, -32])


def test_sleep_gravity_change_needs_gravity():
    with pytest.raises(ValueError, match='sleep.gravity'):
        Sim(XML, 1, 'reference', options=(Options(sleep=Sleep(nbody=1, **PARAMS), terms=('sleep_gravity_change',)),))


@pytest.mark.simulator
def test_sleep_gravity_change_on_simulator():
    """On the simulator the term builds the sleep_gravity_change kernel and never calls its NumPy reference; the
    woken bodies, kept field and loads agree with the cpu Sim's (tests.solver.wiring._sleep_device)."""
    names = ('sleeping', 'quiet_time', 'qvel', 'qacc_warmstart', 'wake_request', 'previous_gravity', 'load')

    def make(device):
        sleep = Sleep(nbody=3, gravity=True, initial=asleep(), **PARAMS)
        return Sim(XML, 1, device, options=(Options(sleep=sleep, terms=('sleep_gravity_change',)),))

    def act(sim):
        sim.step()
        sim.solver('solver').write(gravity=np.array([[0, 0, -8]], np.float32))
        sim.step()

    results = _sleep_device.check(('sleep_gravity_change',), make, act,
                                 lambda sim, _: sim.solver('solver').read(*names))
    assert_array_equal(results['sim']['sleeping'], [[False, False, False]])
    assert_array_equal(results['sim']['load'][0, 1:, 2], [-16, -32])
