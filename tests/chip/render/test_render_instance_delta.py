"""Stable per-view commits of removed, added, moved and rebound render instances on Trainium.

The simulator cases of tests/render/export/test_render_instance_delta.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.export.test_render_instance_delta'))
