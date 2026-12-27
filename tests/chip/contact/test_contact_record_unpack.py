"""Trainium: fixed contact slots unpacked into dense C-order records, bitwise against the record reference and within
the contact_assemble kernel bounds of MuJoCo C, as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.slots.test_contact_record_unpack'))
