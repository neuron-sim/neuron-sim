"""Trainium: the capsule-cylinder contact indices kept after deduplication, checked as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.narrowphase.test_capsule_cylinder_keep_indices'))
