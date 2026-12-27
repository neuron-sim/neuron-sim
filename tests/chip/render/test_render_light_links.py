"""Camera and light layer selection in original instance order on Trainium.

The simulator cases of tests/render/lighting/test_render_light_links.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.lighting.test_render_light_links'))
