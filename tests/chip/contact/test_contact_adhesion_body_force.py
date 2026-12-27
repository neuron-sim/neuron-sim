"""Trainium: net contact wrenches with slot-aligned adhesive pulls from solved frames, against MuJoCo C and the NumPy
reference with the simulator test's tolerances and witnesses."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.material.test_contact_adhesion_body_force'))
