"""sleep_hysteresis with Sleep(decision="hysteresis"): the sleep advance against the sleep step with the operator."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.runtime import launcher
from neuron_sim.sim import Sim
from neuron_sim.solver.sleep import step_sleep
from neuron_sim.solver.sleep.sleep_step.static import BINDING as PORTS
from neuron_sim.solver.solver import Options, Sleep, SleepHysteresis
from neuron_sim.types import make_data_class
from tests.solver.sleep.test_step_sleep_behaviour import PARAMS, XML
from tests.solver.wiring import _sleep_device

RING = ('island', 'samples', 'durations', 'head', 'count', 'elapsed', 'asleep')
LINKED = dict(edges=np.broadcast_to(np.array([[0, 1]], np.int32), (2, 1, 2)).copy(), valid=np.ones((2, 1), bool))


def bodies(nenv=2):
    """Three slow sleep bodies per environment, each below the speed thresholds."""
    qvel = np.zeros((nenv, 3, 6), np.float32)
    qvel[:, :, 0] = [1 / 32, -1 / 64, 1 / 128]
    qvel[:, :, 5] = [0, 1 / 32, 0]
    position = np.broadcast_to(np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0]], np.float32), (nenv, 3, 3)).copy()
    inertia = np.broadcast_to(np.diag(np.array([1, 1 / 2, 1 / 4], np.float32)), (nenv, 3, 3, 3)).copy()
    return dict(xpos=position, qvel=qvel, inv_mass=np.full((nenv, 3), 1 / 2, np.float32), inv_inertia=inertia)


def snapshot(sim):
    """The sleep advance's state, extra state included, as the sleep step takes it."""
    values = step_sleep.read(sim)
    return make_data_class(values)(sim._data.nenv, sim._data.dtype, **values)


def compare_step(sim, names=None, **hooks):
    """Step once and compare the committed fields with the sleep step on the frame's entry state."""
    entry = snapshot(sim)
    expected = ops.reference('sleep_step')(step_sleep._config(sim._model), entry, **hooks)
    sim.step()
    actual = step_sleep.read(sim)
    for name in names or (*PORTS.writes, *actual.keys() - {*PORTS.reads, *PORTS.writes}):
        assert_array_equal(actual[name], getattr(expected, name), err_msg=name)
    return actual


def decision(data, graph, dynamic, velocity, dt):
    speed = np.maximum(np.hypot.reduce(velocity[..., :3], axis=-1) / data.dtype.type(PARAMS['linear_threshold']),
                       np.hypot.reduce(velocity[..., 3:], axis=-1) / data.dtype.type(PARAMS['angular_threshold']))
    state = ops.reference('sleep_hysteresis', 'HysteresisState')(*(getattr(data, 'ring_' + name) for name in RING))
    result = ops.reference('sleep_hysteresis')(
        state, graph.body_island, np.where(dynamic, speed, 0).astype(data.dtype), dt, 1, 2, PARAMS['sleep_duration'],
        0, graph.wake, reset=data.reset, flags=data.flags)
    outcome = ops.reference('island_sleep_update', 'SleepResult')(
        np.where(dynamic, result.state.elapsed, 0).astype(data.dtype), result.state.asleep & dynamic, result.flags)
    return outcome, {'ring_' + name: np.asarray(value).astype(getattr(data, 'ring_' + name).dtype)
                     for name, value in zip(RING, result.state, strict=True)}


def test_sleep_hysteresis_falls_asleep():
    sleep = Sleep(nbody=3, nedge=1, initial={**bodies(), **LINKED}, decision='hysteresis',
                  hysteresis=SleepHysteresis(capacity=3), **PARAMS)
    sim = Sim(XML, 2, 'reference', options=(Options(sleep=sleep),))
    for _ in range(6):
        actual = compare_step(sim, decision=decision)
    assert actual['sleeping'].all()
    assert actual['ring_count'].max() == 3


@pytest.mark.simulator
def test_sleep_hysteresis_on_the_simulator():
    sleep = Sleep(nbody=3, nedge=1, initial={**bodies(), **LINKED}, decision='hysteresis',
                  hysteresis=SleepHysteresis(capacity=3), **PARAMS)
    sim = Sim(XML, 2, 'sim', options=(Options(sleep=sleep),))
    segment = step_sleep.BINDING.segment
    for _ in range(6):
        actual = compare_step(sim, decision=decision)
        records = [record for record in launcher.last_run()['steps'] if record['segment'] == segment]
        assert [(record['execution'], record['kernel']) for record in records] == [
            ('host', ops.label(segment, 'host'))]
    assert actual['sleeping'].all()


def test_sleep_hysteresis_options_are_checked():
    with pytest.raises(ValueError, match='hysteresis='):
        Sleep(nbody=1, decision='hysteresis', **PARAMS)
    with pytest.raises(ValueError, match='enter_threshold < exit_threshold'):
        SleepHysteresis(capacity=2, enter_threshold=2, exit_threshold=1)


@pytest.mark.simulator
def test_sleep_hysteresis_kernel_on_simulator():
    """The decision runs the sleep_hysteresis kernel on the simulator, never its NumPy reference; the advance's
    state, ring included, agrees with the cpu Sim's after every step (tests.solver.wiring._sleep_device)."""
    def make(device):
        sleep = Sleep(nbody=3, nedge=1, initial={**bodies(), **LINKED}, decision='hysteresis',
                      hysteresis=SleepHysteresis(capacity=3), **PARAMS)
        return Sim(XML, 2, device, options=(Options(sleep=sleep),))

    def act(sim):
        return [step_sleep.read(sim) for _ in range(6) if sim.step() is None]

    def read(sim, frames):
        return {f'{name}_{index}': value for index, frame in enumerate(frames) for name, value in frame.items()}

    results = _sleep_device.check(('sleep_hysteresis',), make, act, read)
    assert results['sim']['sleeping_5'].all() and results['sim']['ring_count_5'].max() == 3
