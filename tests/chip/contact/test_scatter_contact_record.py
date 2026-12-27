"""Trainium: contact records scattered into fixed slots, as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.slots.test_scatter_contact_record'))
