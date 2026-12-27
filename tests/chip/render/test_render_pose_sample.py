"""Sample two committed rigid pose batches in current instance order on Trainium.

The simulator cases of tests/render/export/test_render_pose_sample.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.export.test_render_pose_sample'))
