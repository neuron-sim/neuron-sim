"""Four-tap percentage-closer filtering of world points projected into light-space depth maps on Trainium.

The simulator cases of tests/render/lighting/test_shadow_filter.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.lighting.test_shadow_filter'))
