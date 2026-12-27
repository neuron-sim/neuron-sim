"""Trainium: height-field contact intervals stored in slots, checked as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.hfield.test_hfield_interval_store'))
