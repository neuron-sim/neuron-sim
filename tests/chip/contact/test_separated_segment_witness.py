"""Trainium: witness points of separated segments, checked as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.convex_ccd.test_separated_segment_witness'))
