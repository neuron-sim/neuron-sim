"""sleep_impulse_memory with Sleep(decision="impulse_memory"): the advance against the sleep step with the operator."""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.sim import Sim
from neuron_sim.solver.sleep import step_sleep
from neuron_sim.solver.solver import Options, Sleep, SleepImpulseMemory
from tests.solver.sleep.test_step_sleep_behaviour import PARAMS, XML
from tests.solver.wiring import _sleep_device
from tests.solver.wiring.test_sleep_hysteresis import LINKED, bodies, compare_step

MEMORY = SleepImpulseMemory(decay_rate=1., single_limit=1., accumulated_limit=2., quiet_limit=1 / 2)


def contacts(impulse, nenv=2):
    """Two contact slots, bodies 0-1 (id 3) and 1-2 (id 7); the first carries a point impulse along x."""
    values = np.zeros((nenv, 2, 6), np.float32)
    values[:, 0, 0] = impulse
    return dict(contact_id=np.broadcast_to(np.array([3, 7], np.int32), (nenv, 2)).copy(),
                contact_body=np.broadcast_to(np.array([[0, 1], [1, 2]], np.int32), (nenv, 2, 2)).copy(),
                contact_valid=np.ones((nenv, 2), bool), contact_impulse=values)


def decision(data, graph, dynamic, velocity, dt):
    """The operator on the frame's state: each slot once per body, keyed by its contact id."""
    nenv, nbody = data.sleeping.shape
    body_id = np.broadcast_to(np.arange(nbody, dtype=np.int32), (nenv, nbody))
    impulse = np.hypot.reduce(data.contact_impulse[..., :3], axis=-1)
    result = ops.reference('sleep_impulse_memory')(
        body_id, graph.body_island, dynamic, np.concatenate((data.contact_body[..., 0], data.contact_body[..., 1]), 1),
        np.concatenate((data.contact_id, data.contact_id), 1), np.concatenate((impulse, impulse), 1),
        np.concatenate((data.contact_valid, data.contact_valid), 1), dt, decay_rate=1., single_limit=1.,
        accumulated_limit=2., quiet_limit=1 / 2, sleep_duration=PARAMS['sleep_duration'],
        history=ops.reference('sleep_impulse_memory', 'History')(body_id, data.memory_activity, data.quiet_time,
                                                                 data.sleeping),
        reset=data.reset)
    woken = graph.wake & dynamic
    outcome = ops.reference('island_sleep_update', 'SleepResult')(
        np.where(dynamic & ~woken, result.history.quiet_time, 0).astype(data.dtype),
        result.history.asleep & dynamic & ~woken, data.flags)
    return outcome, {'memory_activity': result.history.activity.astype(data.dtype)}


def test_sleep_impulse_memory_sleeps_and_wakes():
    sleep = Sleep(nbody=3, nedge=1, initial={**bodies(), **LINKED}, decision='impulse_memory', memory=MEMORY,
                  contacts=2, **PARAMS)
    sim = Sim(XML, 2, 'reference', options=(Options(sleep=sleep),))
    solver = sim.solver('solver')
    solver.write(**contacts(0.))
    for _ in range(5):
        actual = compare_step(sim, decision=decision)
    assert actual['sleeping'].all()
    solver.write(**contacts(2.))
    actual = compare_step(sim, decision=decision)
    assert not actual['sleeping'][:, :2].any() and actual['sleeping'][:, 2].all()
    assert actual['memory_activity'][:, :2].min() >= 2


def test_sleep_impulse_memory_options_are_checked():
    with pytest.raises(ValueError, match='memory='):
        Sleep(nbody=1, decision='impulse_memory', contacts=1, **PARAMS)
    with pytest.raises(ValueError, match='set contacts'):
        Sleep(nbody=1, decision='impulse_memory', memory=MEMORY, **PARAMS)
    with pytest.raises(ValueError, match='quiet_limit'):
        SleepImpulseMemory(decay_rate=1., single_limit=1., accumulated_limit=1., quiet_limit=1.)


@pytest.mark.simulator
def test_sleep_impulse_memory_on_simulator():
    """The decision builds the sleep_impulse_memory kernel on the simulator and never calls its NumPy reference;
    the advance's state, the remembered impulse included, agrees with the cpu Sim's after every step
    (tests.solver.wiring._sleep_device)."""
    def make(device):
        sleep = Sleep(nbody=3, nedge=1, initial={**bodies(), **LINKED}, decision='impulse_memory', memory=MEMORY,
                      contacts=2, **PARAMS)
        return Sim(XML, 2, device, options=(Options(sleep=sleep),))

    def act(sim):
        frames = []
        for impulse in (0., 0., 0., 0., 0., 2.):
            sim.solver('solver').write(**contacts(impulse))
            sim.step()
            frames.append(step_sleep.read(sim))
        return frames

    def read(sim, frames):
        return {f'{name}_{index}': value for index, frame in enumerate(frames) for name, value in frame.items()}

    results = _sleep_device.check(('sleep_impulse_memory',), make, act, read)
    assert results['sim']['sleeping_4'].all() and not results['sim']['sleeping_5'][:, :2].any()
