"""contact_nearest_readout on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.sensors.contact import test_contact_nearest_readout as simulator
from tests.support import chip_replay_solver as chip_replay

pytestmark = pytest.mark.chip

chip_replay.replay_module(simulator, globals())
