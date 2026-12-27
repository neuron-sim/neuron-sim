"""postconstraint_current_force on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.solver.postconstraint import test_postconstraint_current_force as simulator
from tests.support import chip_replay_solver as chip_replay

pytestmark = pytest.mark.chip

chip_replay.replay_module(simulator, globals())
