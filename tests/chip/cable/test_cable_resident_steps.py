"""The resident cable program on a NeuronCore over twenty steps, next to the simulator's cable step.

The trajectories of tests/cable/core/test_cable_resident_steps.py on device "trainium": the cable of the step entry
cases (seven environments, frames 0 to 2) steps twenty times with the next frame bound after each, and after every
step its commit is the simulator's within the bound of the cable unit tests (``check``). Without a bind the
resident program steps from its last commit, as the simulator does with a bind after each step.

Written before a chip run: none of these cases has run on a NeuronCore yet.
"""

import pytest

from tests.cable.core.test_cable_resident_steps import STEPS, check, moved, trajectory

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('frame', [0, 1, 2])
def test_bound_steps_on_trainium(frame):
    expected = trajectory('sim', frame)
    check(trajectory('trainium', frame), expected)
    assert moved(expected[0]) > .1


def test_unbound_steps_on_trainium():
    check(trajectory('trainium', 0, STEPS, bind=False), trajectory('sim', 0, STEPS))
