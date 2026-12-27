"""Trainium: fixed capsule-capsule slots against MuJoCo C and the NumPy reference, with the simulator tests' checks,
every launch on the NeuronCore."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.narrowphase.test_narrowphase_capsule_capsule'))
