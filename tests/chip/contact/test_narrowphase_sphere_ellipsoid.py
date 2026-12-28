"""Trainium: the ellipsoid pair margins (sphere-ellipsoid near-surface EPA, capsule-ellipsoid margin, refused
ellipsoid pair margin) against the NumPy reference and MuJoCo C, with the simulator tests' checks, every launch on
the NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.narrowphase.test_ellipsoid_pair_margin'))
