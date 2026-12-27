"""Filters weighted UV footprints across sparse tiles that each map to their own mip chain on Trainium.

The simulator cases of tests/render/texture/test_texture_tile_set.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.texture.test_texture_tile_set'))
