"""single_candidate_slot_maps on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.contact.slots import test_single_candidate_slot_maps as simulator
from tests.support import chip_replay_solver as chip_replay

pytestmark = pytest.mark.chip

chip_replay.replay_module(simulator, globals(), exclude={
    'test_reject_unsupported_group': 'the build refuses the group before any launch',
})
