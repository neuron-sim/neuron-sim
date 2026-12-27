"""cylinder_fifth_slot on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.contact.narrowphase import test_cylinder_fifth_slot as simulator
from tests.support import chip_replay_solver as chip_replay

pytestmark = pytest.mark.chip

chip_replay.replay_module(simulator, globals())
