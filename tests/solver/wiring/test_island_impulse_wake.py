"""island_impulse_wake as a before term with Sleep(contacts=...): impulses wake islands, against the operator."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Options, Sleep
from tests.solver.sleep.test_step_sleep_behaviour import PARAMS, XML
from tests.solver.wiring import _sleep_device

LIMITS = dict(linear_threshold=1 / 4, angular_threshold=1 / 4)


def asleep():
    """Bodies 0 and 1 asleep in one island, body 2 asleep alone; unit masses and inertias."""
    return dict(sleeping=np.ones((1, 3), bool), quiet_time=np.full((1, 3), PARAMS['sleep_duration'], np.float32),
                body_island=np.array([[0, 0, 1]], np.int32), edges=np.array([[[0, 1]]], np.int32),
                valid=np.ones((1, 1), bool), inv_mass=np.ones((1, 3), np.float32),
                inv_inertia=np.broadcast_to(np.eye(3, dtype=np.float32), (1, 3, 3, 3)).copy())


def contact(impulse):
    """One contact (id 9) between bodies 1 and 2 with a normal point impulse along the frame's first row."""
    values = np.zeros((1, 1, 6), np.float32)
    values[0, 0, 0] = impulse
    return dict(contact_id=np.array([[9]], np.int32), contact_body=np.array([[[1, 2]]], np.int32),
                contact_valid=np.ones((1, 1), bool), contact_impulse=values,
                contact_frame=np.eye(3, dtype=np.float32)[None, None].copy(),
                contact_arm=np.zeros((1, 1, 2, 3), np.float32))


def test_island_impulse_wake_wakes_linked_islands():
    sleep = Sleep(nbody=3, nedge=1, contacts=1, initial=asleep(), **PARAMS)
    sim = Sim(XML, 1, 'reference', options=(Options(sleep=sleep, terms=(ops.Use('island_impulse_wake', **LIMITS),)),))
    solver = sim.solver('solver')
    solver.write(**contact(1 / 8))
    sim.step()
    assert solver.read('sleeping')['sleeping'].all()

    solver.write(**contact(1.))
    state = solver.read('body_island', 'fixed', 'quiet_time', 'sleeping', 'inv_mass', 'inv_inertia', 'contact_body',
                        'contact_arm', 'contact_frame', 'contact_id', 'contact_valid', 'contact_impulse', 'edges',
                        'valid')
    expected = ops.reference('island_impulse_wake')(
        state['body_island'], ~state['fixed'], state['quiet_time'], state['sleeping'], state['inv_mass'],
        state['inv_inertia'], state['contact_body'], state['contact_arm'], state['contact_frame'],
        state['contact_id'], state['contact_valid'], state['contact_impulse'], LIMITS['linear_threshold'],
        LIMITS['angular_threshold'], edges=state['edges'], edge_valid=state['valid'])
    assert_array_equal(expected.wake, [[True, True, True]])
    sim.step()
    assert not solver.read('sleeping')['sleeping'].any()


def test_island_impulse_wake_needs_contacts():
    with pytest.raises(ValueError, match='sleep.contacts'):
        Sim(XML, 1, 'reference', options=(Options(sleep=Sleep(nbody=1, **PARAMS),
                                             terms=(ops.Use('island_impulse_wake', **LIMITS),)),))


@pytest.mark.simulator
def test_island_impulse_wake_on_simulator():
    """On the simulator the term builds the island_impulse_wake kernel and never calls its NumPy reference; the
    wake requests, quiet times and sleep flags agree with the cpu Sim's (tests.solver.wiring._sleep_device)."""
    def make(device):
        sleep = Sleep(nbody=3, nedge=1, contacts=1, initial=asleep(), **PARAMS)
        return Sim(XML, 1, device, options=(Options(sleep=sleep, terms=(ops.Use('island_impulse_wake', **LIMITS),)),))

    def act(sim):
        sim.solver('solver').write(**contact(1 / 8))
        sim.step()
        sim.solver('solver').write(**contact(1.))
        sim.step()

    results = _sleep_device.check(('island_impulse_wake',), make, act,
                                 lambda sim, _: sim.solver('solver').read('sleeping', 'quiet_time', 'wake_request'))
    assert not results['sim']['sleeping'].any()
