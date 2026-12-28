"""sleep_support_loss as a before term with Sleep(contacts=...): lost load paths against the operator."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Options, Sleep
from tests.solver.sleep.test_step_sleep_behaviour import PARAMS, XML
from tests.solver.wiring import _sleep_device

UP = (0., 0., 1.)
CUTOFFS = dict(min_alignment=1 / 2, min_force=0.)


def stack():
    """Body 0 fixed; bodies 1 and 2 asleep in one island, 1 resting on 0 and 2 on 1."""
    return dict(fixed=np.array([[True, False, False]]), sleeping=np.array([[False, True, True]]),
                quiet_time=np.array([[0, 1, 1]], np.float32) * PARAMS['sleep_duration'],
                body_island=np.array([[-1, 0, 0]], np.int32), edges=np.array([[[1, 2]]], np.int32),
                valid=np.ones((1, 1), bool), inv_mass=np.array([[0, 1, 1]], np.float32),
                inv_inertia=np.broadcast_to(np.eye(3, dtype=np.float32), (1, 3, 3, 3)).copy())


def contacts(valid):
    normal = np.zeros((1, 2, 3), np.float32)
    normal[..., 2] = 1
    return dict(contact_id=np.array([[5, 6]], np.int32), contact_body=np.array([[[0, 1], [1, 2]]], np.int32),
                contact_valid=np.array([valid]), contact_normal=normal, contact_force=np.ones((1, 2), np.float32))


def test_sleep_support_loss_wakes_unsupported_sleepers():
    sleep = Sleep(nbody=3, nedge=1, contacts=2, initial=stack(), **PARAMS)
    term = ops.Use('sleep_support_loss', up=UP, **CUTOFFS)
    sim = Sim(XML, 1, 'reference', options=(Options(sleep=sleep, terms=(term,)),))
    solver = sim.solver('solver')
    solver.write(**contacts([True, True]))
    sim.step()
    assert_array_equal(solver.read('support_valid')['support_valid'], [[True, True]])
    assert_array_equal(solver.read('sleeping')['sleeping'], [[False, True, True]])

    solver.write(**contacts([False, True]))
    state = solver.read('fixed', 'sleeping', 'quiet_time', 'contact_id', 'contact_body', 'contact_valid',
                        'contact_normal', 'contact_force', 'support_contact_id', 'support_edges', 'support_valid')
    previous = ops.reference('sleep_support_loss', 'SupportHistory')(
        state['support_contact_id'], state['support_edges'], state['support_valid'])
    expected = ops.reference('sleep_support_loss')(
        state['fixed'], state['sleeping'], state['quiet_time'], state['contact_id'], state['contact_body'],
        state['contact_valid'], state['contact_normal'], state['contact_force'], np.array([UP], np.float32),
        previous, **CUTOFFS)
    assert_array_equal(expected.wake, [[False, True, True]])
    sim.step()
    after = solver.read('sleeping', 'support_contact_id', 'support_edges', 'support_valid')
    assert_array_equal(after['sleeping'], [[False, False, False]])
    assert_array_equal(after['support_contact_id'], expected.history.contact_id)
    assert_array_equal(after['support_edges'], expected.history.edges)
    assert_array_equal(after['support_valid'], expected.history.valid)


def test_sleep_support_loss_needs_contacts():
    with pytest.raises(ValueError, match='sleep.contacts'):
        Sim(XML, 1, 'reference', options=(Options(sleep=Sleep(nbody=1, **PARAMS),
                                             terms=(ops.Use('sleep_support_loss', up=UP, **CUTOFFS),)),))


@pytest.mark.simulator
def test_sleep_support_loss_on_simulator():
    """On the simulator the term builds the sleep_support_loss kernel and never calls its NumPy reference; the
    woken sleepers and the support history agree with the cpu Sim's (tests.solver.wiring._sleep_device)."""
    names = ('sleeping', 'quiet_time', 'wake_request', 'support_contact_id', 'support_edges', 'support_valid')

    def make(device):
        sleep = Sleep(nbody=3, nedge=1, contacts=2, initial=stack(), **PARAMS)
        term = ops.Use('sleep_support_loss', up=UP, **CUTOFFS)
        return Sim(XML, 1, device, options=(Options(sleep=sleep, terms=(term,)),))

    def act(sim):
        for valid in ([True, True], [False, True]):
            sim.solver('solver').write(**contacts(valid))
            sim.step()

    results = _sleep_device.check(('sleep_support_loss',), make, act,
                                 lambda sim, _: sim.solver('solver').read(*names))
    assert_array_equal(results['sim']['sleeping'], [[False, False, False]])
