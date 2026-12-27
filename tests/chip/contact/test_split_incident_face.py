"""split_incident_face on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.contact.convex_ccd import test_split_incident_face as simulator
from tests.support import chip_replay_solver as chip_replay

pytestmark = pytest.mark.chip

chip_replay.replay_module(simulator, globals(), exclude={
    'test_mixed_contacts': 'checks the kernel contract on host values; it launches nothing',
})
