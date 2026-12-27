"""Trainium: the source geometry, slot and count of each assembled contact, bitwise against the expected origins as in
the simulator test, standalone and as a stage of a resident plan."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.core.test_resident_contact_origin'))
