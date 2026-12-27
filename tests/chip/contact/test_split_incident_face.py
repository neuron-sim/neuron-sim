"""split_incident_face on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.convex_ccd.test_split_incident_face', exclude={
    'test_mixed_contacts': 'checks the kernel contract on host values; it launches nothing',
}))
