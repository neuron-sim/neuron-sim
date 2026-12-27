"""Trainium: the slot map of mixed contact groups, checked as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.slots.test_mixed_contact_slot_map'))
