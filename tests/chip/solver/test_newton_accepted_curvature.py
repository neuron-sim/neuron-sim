"""newton_accepted_curvature on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.solver.newton import test_newton_accepted_curvature as simulator
from tests.support import chip_replay_solver as chip_replay

pytestmark = pytest.mark.chip

chip_replay.replay_module(simulator, globals())
