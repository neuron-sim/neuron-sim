"""Trainium: the group map of mixed-width contact slots, as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.slots.test_mixed_width_group_map'))
