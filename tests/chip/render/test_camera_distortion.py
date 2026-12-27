"""Brown-Conrady lens warp of batched pinhole raster frames on Trainium.

The simulator cases of tests/render/core/test_camera_distortion.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.core.test_camera_distortion'))
