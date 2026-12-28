"""The resident cable program on a NeuronCore over twenty steps, next to the simulator's cable step.

The trajectories of tests/cable/core/test_cable_resident_steps.py on device "trainium": the cable of the step entry
cases (seven environments, frames 0 to 2) steps twenty times with the next frame bound after each, and after every
step its commit is the simulator's within the bound of the cable unit tests (``check``). Without a bind both
devices step from the last commit, and a term that loads the bound frame (``cable_buoyancy``) loads one step only.

Written before a chip run: none of these cases has run on a NeuronCore yet.
"""

import pytest

import neuron_sim as ns
from tests.cable.core.test_cable_resident_steps import STEPS, check, moved, trajectory

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('frame', [0, 1, 2])
def test_bound_steps_on_trainium(frame):
    expected = trajectory('sim', frame)
    check(trajectory('trainium', frame), expected)
    assert moved(expected[0]) > .1


def test_unbound_steps_on_trainium():
    check(trajectory('trainium', 0, STEPS, bind=False), trajectory('sim', 0, STEPS, bind=False))


def test_unbound_steps_with_a_load_term_on_trainium():
    from tests.cable.wiring.test_cable_buoyancy import WATER

    terms = (ns.ops.Use('cable_buoyancy', **WATER),)
    check(trajectory('trainium', 0, 4, bind=False, terms=terms), trajectory('sim', 0, 4, bind=False, terms=terms))
