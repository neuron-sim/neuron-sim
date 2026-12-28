"""sleep_island_energy with Sleep(decision="island_energy"): the sleep advance against the sleep step with the operator."""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.sim import Sim
from neuron_sim.solver.sleep import step_sleep
from neuron_sim.solver.solver import Options, Sleep, SleepEnergyLimits
from tests.solver.sleep.test_step_sleep_behaviour import PARAMS, XML
from tests.solver.wiring import _sleep_device
from tests.solver.wiring.test_sleep_hysteresis import LINKED, bodies, compare_step

LIMIT = 1e-2


def decision(data, graph, dynamic, velocity, dt):
    rotation = _math.quat_to_mat(data.xquat)
    diagonal = np.diagonal(rotation.swapaxes(-1, -2) @ data.inv_inertia @ rotation, axis1=-2, axis2=-1)
    energy = ops.reference('sleep_island_energy')(
        graph.body_island, np.divide(1, data.inv_mass, out=np.zeros_like(data.inv_mass), where=data.inv_mass > 0),
        velocity[..., :3].copy(), velocity[..., 3:].copy(),
        np.divide(1, diagonal, out=np.zeros_like(diagonal), where=diagonal > 0), data.xquat, LIMIT, np.inf,
        kinematic=~dynamic)
    labels = graph.body_island
    quiet = np.take_along_axis(energy.candidate, np.maximum(labels, 0), axis=1) & (labels >= 0)
    limit = np.finfo(data.dtype).max
    result = ops.reference('island_sleep_update')(
        labels, dynamic, velocity[..., :3], velocity[..., 3:], limit, limit, PARAMS['sleep_duration'], dt,
        data.quiet_time, data.sleeping, graph.wake | (dynamic & ~quiet), data.edges[:, :0], data.valid[:, :0],
        data.flags)
    return result, {}


def test_sleep_island_energy_decision():
    initial = {**bodies(), **LINKED}
    initial['qvel'][1, 2, 0] = 1 / 10
    initial['qvel'][1, 0, 0] = 1
    sleep = Sleep(nbody=3, nedge=1, initial=initial, decision='island_energy',
                  energy=SleepEnergyLimits(activity_threshold=LIMIT), **PARAMS)
    sim = Sim(XML, 2, 'reference', options=(Options(sleep=sleep),))
    for _ in range(5):
        actual = compare_step(sim, decision=decision)
    assert actual['sleeping'][0].all()
    assert actual['sleeping'][1, 2] and initial['qvel'][1, 2, 0] > PARAMS['linear_threshold']
    assert not actual['sleeping'][1, :2].any()


@pytest.mark.simulator
def test_sleep_island_energy_on_simulator():
    """The decision builds the sleep_island_energy kernel (launched port by port) and the island_sleep_update
    kernel on the simulator and never calls their NumPy references; the advance's state agrees with the cpu
    Sim's after every step (tests.solver.wiring._sleep_device)."""
    def make(device):
        initial = {**bodies(), **LINKED}
        initial['qvel'][1, 2, 0] = 1 / 10
        initial['qvel'][1, 0, 0] = 1
        sleep = Sleep(nbody=3, nedge=1, initial=initial, decision='island_energy',
                      energy=SleepEnergyLimits(activity_threshold=LIMIT), **PARAMS)
        return Sim(XML, 2, device, options=(Options(sleep=sleep),))

    def act(sim):
        return [step_sleep.read(sim) for _ in range(5) if sim.step() is None]

    def read(sim, frames):
        return {f'{name}_{index}': value for index, frame in enumerate(frames) for name, value in frame.items()}

    results = _sleep_device.check(('sleep_island_energy', 'island_sleep_update'), make, act, read)
    assert results['sim']['sleeping_4'][0].all() and not results['sim']['sleeping_4'][1, :2].any()
