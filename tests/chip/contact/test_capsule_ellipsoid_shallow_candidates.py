"""capsule_ellipsoid_shallow_candidates on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.narrowphase.test_capsule_ellipsoid_shallow_candidates'))
