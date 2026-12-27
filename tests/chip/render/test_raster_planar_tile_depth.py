"""Pixel-parallel nearest-depth reduction over one retained planar raster tile, on Trainium.

The simulator cases of tests/render/core/test_raster_planar_tile_depth.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.core.test_raster_planar_tile_depth'))
