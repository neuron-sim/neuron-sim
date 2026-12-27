"""Trainium: the second height-field sphere pair of mixed ranges, checked as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.hfield.test_hfield_sphere_mixed_ranges'))
