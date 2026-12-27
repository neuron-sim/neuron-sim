"""Trainium: contact margins read from fixed slots, against the slot references as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.slots.test_fixed_slot_margin'))
