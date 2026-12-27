"""Trainium: fixed contact slots refreshed over two frames, checked as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.slots.test_refresh_fixed_slots_kernel'))
