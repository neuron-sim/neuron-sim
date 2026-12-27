"""Trainium: height-field mesh prisms refreshed per step, checked as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.hfield.test_mesh_refresh'))
