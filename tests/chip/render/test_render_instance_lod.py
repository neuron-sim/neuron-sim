"""Screen-space level-of-detail selection with hysteresis for visible renderer instances on Trainium.

The simulator cases of tests/render/export/test_render_instance_lod.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.export.test_render_instance_lod'))
