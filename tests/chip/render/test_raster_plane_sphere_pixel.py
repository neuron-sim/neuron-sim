"""Resolve one retained camera-space primitive against one sphere for a single pixel on Trainium.

The simulator cases of tests/render/core/test_raster_plane_sphere_pixel.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.core.test_raster_plane_sphere_pixel'))
