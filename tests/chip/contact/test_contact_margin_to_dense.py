"""Trainium: contact margins of fixed slots written as dense C-order rows, as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.slots.test_contact_margin_to_dense'))
