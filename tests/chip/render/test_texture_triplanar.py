"""Samples color and normal mip chains along three world-axis projections and blends them by the surface normal.

The simulator cases of tests/render/texture/test_texture_triplanar.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.texture.test_texture_triplanar'))
