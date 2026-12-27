"""Trainium: contact dimensions of fixed slots written as dense C-order rows, exactly as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.slots.test_contact_dim_to_dense'))
