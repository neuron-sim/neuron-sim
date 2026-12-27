"""World-anchored, rotation-stable directional shadow cascades on Trainium.

The simulator cases of tests/render/lighting/test_shadow_stable_cascades.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.lighting.test_shadow_stable_cascades'))
