"""Trainium: the 50-contact limit of height-field capsule pairs, checked as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.hfield.test_hfield_capsule_limit'))
