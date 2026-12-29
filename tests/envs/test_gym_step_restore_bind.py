"""GymStep makes the binds of a step on the live Sim, so a restore steps as with ``sim.step``.

``Sim.step`` first calls the ``before_step`` of every topic handle and frame owner (a free cable binds the rows a
restore, ``set_state``, fork or load put back with this Sim's controls, and the rows that stepped since their bind).
``GymStep.step`` steps a copy of the Sim whose handles work on the live Sim. Before the fix that bind was made
through the copy's ``sim.step``, so it landed on the live Sim, the copy stepped without it and the live batch was
then replaced by the copy's: a restored cable stepped with the saved batch controls, not with the Sim's.

The cpu case uses a frame owner of ``Sim._step_hooks`` that writes through the Sim it holds, as the cable owner does;
the simulator and trainium cases (launches in the NKI simulator, tests/support/simulated_trainium.py) use a free
cable. The cpu and simulator cases failed before the fix. Each compares ``GymStep.step`` with ``sim.step`` from the same restored state, bit for bit.
tests/chip/envs/test_gym_step_restore_bind.py runs the trainium case on a NeuronCore.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim.envs.gym_step_extension import GymStep
from neuron_sim.io.state import step_batch_views as views
from neuron_sim.sim import Sim
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.core.test_step_cable_behaviour import XML
from tests.support.cases.gym_batch_scenarios import FIELDS, slide_model

COUNT = 3
OTHER = dict(stiffness=np.float32(4.0), speed=np.float32(-0.625))
POINTS = ('stepped', 'written', 'first')


class Owner:
    """A frame owner outside a topic handle: after a restore it sets ``qvel`` 1 in the restored rows of the Sim it
    holds before the next step, replacing that Sim's batch as a free cable's rebind does on the host."""

    topic = 'probe'

    def __init__(self, sim):
        self._sim, self._rows = sim, None

    @property
    def needs_before_step(self):
        return self._rows is not None

    def restored_rows(self, rows):
        self._rows = np.ones(self._sim.nenv, bool) if rows is None else rows

    def before_step(self):
        if self._rows is None:
            return False
        ids = np.flatnonzero(self._rows)
        self._rows = None
        data = self._sim._data
        qvel = data.qvel.copy()
        qvel[ids] = 1
        self._sim._data = data.replace(qvel=qvel)       # a new batch, as the cable owner's rebind makes
        return True


def probed():
    """A cpu Sim with batch views (as GymStep adds them) and an ``Owner``."""
    sim = Sim(slide_model(), COUNT, 'cpu')
    views.enable(sim)
    sim._step_hooks.append(Owner(sim))
    return sim


def test_a_restore_bind_lands_on_the_stepped_state_on_cpu():
    action = np.zeros((COUNT, 2), np.float32)
    source = probed()
    source.step()
    state = source.get_state()
    plain = probed()
    plain.set_state(state)
    plain.write(ctrl=action)
    plain.step()
    env = GymStep(probed(), fields=FIELDS)
    env.sim.set_state(state)
    env.step(action)
    for name in ('qpos', 'qvel', 'time'):
        assert_array_equal(env.sim.read(name)[name], plain.read(name)[name], err_msg=name)
    assert np.all(env.sim.read('qvel')['qvel'] == 1)        # the bind reached the stepped state


def viewed(device):
    """A Sim with the first frame of the step entry cases attached as ``ns.cable.Options`` and batch views."""
    sim = Sim(XML, COUNT, device)
    target, controls = cases.inputs(COUNT, 0, None)
    sim.attach(ns.cable.Options(target, cases.MATERIALS, controls), ns.sensors.Options(views=True))
    return sim


def saved(device, point):
    sim = viewed(device)
    if point != 'first':
        sim.step()
    if point == 'written':
        sim.solver('cable').write()
    return sim.get_state()


def other(device):
    """A Sim whose cable controls are ``OTHER``: it stepped once and bound its next frame with them."""
    sim = viewed(device)
    sim.step()
    sim.solver('cable').write(**OTHER)
    return sim


def restored_steps(device, point):
    """The cable commit after one ``sim.step`` and after one ``GymStep.step`` of a Sim with the controls ``OTHER``,
    from the state saved at ``point`` put back with ``set_state``."""
    state = saved(device, point)
    plain = other(device)
    plain.set_state(state)
    plain.step()
    env = GymStep(other(device))
    env.sim.set_state(state)
    env.step(np.zeros((COUNT, 0), np.float32))
    return env.sim.solver('cable').committed(), plain.solver('cable').committed()


def same(actual, wanted):
    assert actual.keys() == wanted.keys()
    for name, value in wanted.items():
        assert_array_equal(actual[name], value, err_msg=name)


@pytest.mark.simulator
@pytest.mark.parametrize('point', POINTS)
def test_a_restored_cable_steps_as_with_sim_step(point):
    same(*restored_steps('sim', point))


@pytest.mark.simulator
def test_a_restored_cable_steps_as_with_sim_step_on_trainium():
    """Trainium (launches in the NKI simulator): the GymStep step gives the ``sim.step`` one bit for bit. This held
    before the fix too: the trainium rebind writes the device tensors that the staged copy shares; the case keeps
    the bind made on the live Sim before the copy from breaking it."""
    from tests.support.simulated_trainium import trainium

    with trainium():
        same(*restored_steps('trn', 'stepped'))


def test_a_refused_action_changes_nothing():
    """The action is checked before the binds, so a refused one leaves the pending restore bind in place."""
    env = GymStep(probed(), fields=FIELDS)
    env.sim.set_state(env.sim.get_state())
    before = env.sim.read('qvel')['qvel']
    with pytest.raises(ns.errors.ShapeError):
        env.step(np.zeros((COUNT, 3), np.float32))
    assert_array_equal(env.sim.read('qvel')['qvel'], before)
    assert env.sim._step_hooks[0].needs_before_step
