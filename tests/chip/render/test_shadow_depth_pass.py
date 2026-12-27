"""Two-sided homogeneous shadow rasterization on environment partitions on Trainium.

The simulator cases of tests/render/lighting/test_shadow_depth_pass.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.lighting.test_shadow_depth_pass'))
