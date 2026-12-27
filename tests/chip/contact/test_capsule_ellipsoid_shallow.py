"""Trainium: the shallow capsule-ellipsoid query, against MuJoCo C and the NumPy reference as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.narrowphase.test_capsule_ellipsoid_shallow'))
