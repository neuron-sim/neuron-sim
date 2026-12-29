"""The resident cable program on a NeuronCore over twenty steps, next to the simulator's cable step.

The trajectories of tests/cable/core/test_cable_resident_steps.py on device "trainium": the cable of the step entry
cases (seven environments, frames 0 to 2) steps twenty times with the next frame bound after each, and after every
step its commit is the simulator's within the cable bound carried over the steps (``check_followed``: every launch
has the inputs of the simulator's step followed from the chip's state, each step is that step within the kernel
bound, and the simulator's own trajectory within the kernel bound plus the difference the steps propagate). Without
a bind both devices step from the last commit, and a term that loads the bound frame (``cable_buoyancy``) loads one
step only.

Chip day r2: with the single-step bound alone the twenty-step trajectories parted from the simulator's by up to
1.11 of it at steps 15 to 20, the float32 error of the earlier steps carried forward (see ``check_followed``).
"""

import pytest

import neuron_sim as ns
from tests.cable.core.test_cable_resident_steps import STEPS, check, check_followed, follow, moved, trajectory

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('frame', [0, 1, 2])
def test_bound_steps_on_trainium(frame):
    expected = trajectory('sim', frame)
    check_followed(*follow(lambda device, after: trajectory(device, frame, after=after)), expected)
    assert moved(expected[0]) > .1


def test_unbound_steps_on_trainium():
    expected = trajectory('sim', 0, STEPS, bind=False)
    check_followed(*follow(lambda device, after: trajectory(device, 0, STEPS, bind=False, after=after)), expected)


def test_unbound_steps_with_a_load_term_on_trainium():
    from tests.cable.wiring.test_cable_buoyancy import WATER

    terms = (ns.ops.Use('cable_buoyancy', **WATER),)
    check(trajectory('trainium', 0, 4, bind=False, terms=terms), trajectory('sim', 0, 4, bind=False, terms=terms))
