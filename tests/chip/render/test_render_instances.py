"""External instance frames from current body poses and a static instance table on Trainium.

The simulator cases of tests/render/export/test_render_instances.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.export.test_render_instances'))
