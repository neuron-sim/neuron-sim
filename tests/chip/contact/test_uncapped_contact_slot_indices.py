"""Trainium: masked slot writes of uncapped contacts, checked as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.slots.test_uncapped_contact_slot_indices'))
