"""sleep_constraint_target as a before term with Sleep(targets=...): changed targets wake islands (operator check)."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Options, Sleep
from tests.solver.sleep.test_step_sleep_behaviour import PARAMS, XML
from tests.solver.wiring import _sleep_device

FIELDS = ('id', 'body', 'position', 'velocity', 'enabled')


def asleep():
    """Bodies 0 and 1 asleep, joined by a valid edge; body 2 asleep alone."""
    return dict(sleeping=np.ones((1, 3), bool), quiet_time=np.full((1, 3), PARAMS['sleep_duration'], np.float32),
                body_island=np.array([[0, 0, 1]], np.int32), edges=np.array([[[0, 1]]], np.int32),
                valid=np.ones((1, 1), bool), inv_mass=np.ones((1, 3), np.float32))


def target(position):
    """One enabled target (id 4) on body 0 against a fixed end."""
    return dict(target_id=np.array([[4]], np.int32), target_body=np.array([[[0, -1]]], np.int32),
                target_position=np.array([[position]], np.float32), target_velocity=np.zeros((1, 1), np.float32),
                target_enabled=np.ones((1, 1), bool))


def test_sleep_constraint_target_wakes_on_change():
    sleep = Sleep(nbody=3, nedge=1, targets=1, initial=asleep(), **PARAMS)
    sim = Sim(XML, 1, 'reference', options=(Options(sleep=sleep, terms=('sleep_constraint_target',)),))
    solver = sim.solver('solver')
    solver.write(**target(1 / 2))
    sim.step()
    assert not solver.read('sleeping')['sleeping'][:, :2].any()
    for _ in range(5):
        sim.step()
    assert solver.read('sleeping')['sleeping'].all()

    solver.write(**target(1 / 4))
    state = solver.read('body_island', 'quiet_time', 'sleeping', 'edges', 'valid',
                        *(f'target_{name}' for name in FIELDS), *(f'target_history_{name}' for name in FIELDS))
    targets = ops.reference('sleep_constraint_target', 'ConstraintTargets')
    expected = ops.reference('sleep_constraint_target')(
        targets(*(state[f'target_{name}'] for name in FIELDS)),
        targets(*(state[f'target_history_{name}'] for name in FIELDS)),
        state['body_island'], state['quiet_time'], state['sleeping'], state['edges'], state['valid'])
    assert_array_equal(expected.changed, [[True]])
    assert_array_equal(expected.wake, [[True, True, False]])
    sim.step()
    after = solver.read('sleeping', *(f'target_history_{name}' for name in FIELDS))
    assert_array_equal(after['sleeping'], [[False, False, True]])
    for name, value in zip(FIELDS, expected.history, strict=True):
        assert_array_equal(after[f'target_history_{name}'], value, err_msg=name)


def test_sleep_constraint_target_needs_targets():
    with pytest.raises(ValueError, match='sleep.targets'):
        Sim(XML, 1, 'reference', options=(Options(sleep=Sleep(nbody=1, **PARAMS), terms=('sleep_constraint_target',)),))


@pytest.mark.simulator
def test_sleep_constraint_target_on_simulator():
    """On the simulator the term builds the sleep_constraint_target kernel and never calls its NumPy reference; the
    woken islands and the target history agree with the cpu Sim's (tests.solver.wiring._sleep_device)."""
    names = ('sleeping', 'quiet_time', 'wake_request', *(f'target_history_{name}' for name in FIELDS))

    def make(device):
        sleep = Sleep(nbody=3, nedge=1, targets=1, initial=asleep(), **PARAMS)
        return Sim(XML, 1, device, options=(Options(sleep=sleep, terms=('sleep_constraint_target',)),))

    def act(sim):
        sim.solver('solver').write(**target(1 / 2))
        sim.step()

    results = _sleep_device.check(('sleep_constraint_target',), make, act,
                                 lambda sim, _: sim.solver('solver').read(*names))
    assert_array_equal(results['sim']['sleeping'], [[False, False, True]])
