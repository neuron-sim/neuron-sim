"""Trainium: capsule contacts against one height-field prism, against MuJoCo C as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.hfield.test_hfield_capsule_prism'))
