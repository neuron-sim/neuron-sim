"""Trainium: the external witness point of an ellipsoid, checked as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.narrowphase.test_ellipsoid_external_witness'))
