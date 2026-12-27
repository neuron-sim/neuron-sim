"""Screen-space ambient occlusion from twelve hemisphere probes per receiver with a 3x3 filter on Trainium.

The simulator cases of tests/render/texture/test_screen_occlusion.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.texture.test_screen_occlusion'))
