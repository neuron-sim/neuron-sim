"""tendon_shortened_path on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.rigid.tendons import test_tendon_shortened_path as simulator
from tests.support import chip_replay_solver as chip_replay

pytestmark = pytest.mark.chip

chip_replay.replay_module(simulator, globals())
