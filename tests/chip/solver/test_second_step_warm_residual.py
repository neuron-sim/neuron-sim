"""second_step_warm_residual on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.solver.core import test_second_step_warm_residual as simulator
from tests.support import chip_replay_solver as chip_replay

pytestmark = pytest.mark.chip

chip_replay.replay_module(simulator, globals())
