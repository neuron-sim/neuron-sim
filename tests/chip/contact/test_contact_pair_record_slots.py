"""Trainium: C-order contact records placed in their pair slots, checked as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.slots.test_contact_pair_record_slots'))
