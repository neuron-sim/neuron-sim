"""Trainium: the constraint force rows of each contact slot, bitwise as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.core.test_contact_slot_force_rows'))
