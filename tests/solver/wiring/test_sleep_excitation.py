"""sleep_excitation with Sleep(wake="excitation"): the sleep advance against the sleep step with the operator."""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.sim import Sim
from neuron_sim.solver.sleep import step_sleep
from neuron_sim.solver.solver import Options, Sleep, SleepExcitation
from tests.solver.sleep.test_step_sleep_behaviour import PARAMS, XML
from tests.solver.wiring import _sleep_device
from tests.solver.wiring.test_sleep_hysteresis import LINKED, bodies, compare_step

LIMITS = dict(single_limit=1 / 100, accumulated_limit=3 / 200, decay=9 / 10)


def wake(data, velocity, live, dt):
    nbody = data.body_island.shape[1]
    fresh = data.reset[:, None]
    history = ops.reference('sleep_excitation', 'History')(
        np.where(fresh[..., None], False, data.activity_members), np.where(fresh, 0, data.activity_load))
    result = ops.reference('sleep_excitation')(
        data.body_island[:, None, :] == np.arange(nbody)[None, :, None], data.sleeping, data.fixed | ~live[:, None],
        data.xpos, data.xpos, data.xfrc_applied, data.inv_mass, data.inv_inertia, dt, history=history, **LIMITS)
    return result.wake, {'activity_members': result.history.members,
                         'activity_load': result.history.activity.astype(data.activity_load.dtype)}


def test_sleep_excitation_accumulated_load_wakes():
    initial = {**bodies(), **LINKED}
    initial['qvel'][:] = 0
    initial.update(sleeping=np.ones((2, 3), bool), quiet_time=np.full((2, 3), PARAMS['sleep_duration'], np.float32),
                   body_island=np.broadcast_to(np.array([0, 0, 1], np.int32), (2, 3)).copy())
    sleep = Sleep(nbody=3, nedge=1, initial=initial, wake='excitation', excitation=SleepExcitation(**LIMITS), **PARAMS)
    sim = Sim(XML, 2, 'reference', options=(Options(sleep=sleep),))
    load = np.zeros((2, 3, 6), np.float32)
    load[0, 0, 0] = 1 / 10
    woke = []
    for _ in range(4):
        sim.solver('solver').write(xfrc_applied=load)
        actual = compare_step(sim, wake=wake)
        woke.append(not actual['sleeping'][0, 0])
    assert woke == [False, False, True, True]
    assert actual['sleeping'][1].all()


@pytest.mark.simulator
def test_sleep_excitation_on_simulator():
    """The wake test builds the sleep_excitation kernel (launched port by port, a cleared history as zeroed
    ports) on the simulator and never calls its NumPy reference; the advance's state, the remembered load
    included, agrees with the cpu Sim's after every step (tests.solver.wiring._sleep_device)."""
    def make(device):
        initial = {**bodies(), **LINKED}
        initial['qvel'][:] = 0
        initial.update(sleeping=np.ones((2, 3), bool),
                       quiet_time=np.full((2, 3), PARAMS['sleep_duration'], np.float32),
                       body_island=np.broadcast_to(np.array([0, 0, 1], np.int32), (2, 3)).copy())
        sleep = Sleep(nbody=3, nedge=1, initial=initial, wake='excitation', excitation=SleepExcitation(**LIMITS),
                      **PARAMS)
        return Sim(XML, 2, device, options=(Options(sleep=sleep),))

    def act(sim):
        load = np.zeros((2, 3, 6), np.float32)
        load[0, 0, 0] = 1 / 10
        frames = []
        for _ in range(4):
            sim.solver('solver').write(xfrc_applied=load)
            sim.step()
            frames.append(step_sleep.read(sim))
        return frames

    def read(sim, frames):
        return {f'{name}_{index}': value for index, frame in enumerate(frames) for name, value in frame.items()}

    results = _sleep_device.check(('sleep_excitation',), make, act, read)
    assert [not results['sim'][f'sleeping_{index}'][0, 0] for index in range(4)] == [False, False, True, True]
