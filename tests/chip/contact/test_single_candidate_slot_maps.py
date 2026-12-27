"""single_candidate_slot_maps on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.slots.test_single_candidate_slot_maps', exclude={
    'test_reject_unsupported_group': 'the build refuses the group before any launch',
}))
