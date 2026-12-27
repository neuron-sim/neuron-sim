"""Arbitrate one camera ray between a posed cylinder and a retained camera-space primitive, on Trainium.

The simulator cases of tests/render/core/test_raster_cylinder_depth.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.core.test_raster_cylinder_depth'))
