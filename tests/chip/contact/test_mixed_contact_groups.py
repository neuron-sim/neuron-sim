"""Trainium: capped and fixed contact groups imported into their slots over frame sequences, bitwise against the
reference slots and within the contact_assemble kernel bounds, as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.slots.test_mixed_groups'))
