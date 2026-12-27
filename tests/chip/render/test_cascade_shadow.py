"""Directional shadow cascades fitted to batched perspective cameras and filtered against per-cascade depth maps.

The simulator cases of tests/render/lighting/test_cascade_shadow.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.lighting.test_cascade_shadow'))
