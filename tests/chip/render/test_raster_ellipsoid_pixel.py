"""Arbitrate one world-space pixel ray against a posed ellipsoid and keep the nearer hit on Trainium.

The simulator cases of tests/render/core/test_raster_ellipsoid_pixel.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.core.test_raster_ellipsoid_pixel'))
