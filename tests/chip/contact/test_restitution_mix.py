"""Trainium: two-material restitution mixing for every rule, bitwise against the NumPy reference as in the
simulator test (rebinding, broadcast and mask, invalid lanes)."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.material.test_restitution_mix'))
