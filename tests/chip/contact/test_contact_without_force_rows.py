"""Trainium: contact-local forces recovered from same-frame constraint rows, checked as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.core.test_contact_without_force_rows'))
