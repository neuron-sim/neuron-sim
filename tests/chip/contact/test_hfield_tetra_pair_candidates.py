"""hfield_tetra_pair_candidates on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.contact.hfield import test_hfield_tetra_pair_candidates as simulator
from tests.support import chip_replay_solver as chip_replay

pytestmark = pytest.mark.chip

chip_replay.replay_module(simulator, globals())
