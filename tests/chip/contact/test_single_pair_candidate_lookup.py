"""Trainium: candidate slots looked up for single-pair records, checked as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.slots.test_single_pair_candidate_lookup'))
