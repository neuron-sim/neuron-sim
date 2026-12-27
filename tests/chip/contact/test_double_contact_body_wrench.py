"""Trainium: body wrenches of two contacts on one pair, against MuJoCo C and the NumPy reference with the simulator
test's tolerances and witnesses."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.core.test_double_contact_body_wrench'))
