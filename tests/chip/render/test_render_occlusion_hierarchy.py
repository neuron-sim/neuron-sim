"""Same-frame depth pyramid occlusion test and stable submission of surviving instances on Trainium.

The simulator cases of tests/render/export/test_render_occlusion_hierarchy.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.export.test_render_occlusion_hierarchy'))
