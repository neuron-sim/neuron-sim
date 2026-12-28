"""Trainium: the deep sphere-ellipsoid EPA kernel, against MuJoCo C and the NumPy reference as in the simulator
test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.narrowphase.test_sphere_ellipsoid_native_deep'))
