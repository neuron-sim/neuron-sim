"""Trainium: separated convex pairs written to their candidate slots, checked as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.convex_ccd.test_convex_separated_slots'))
