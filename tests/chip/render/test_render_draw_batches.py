"""Stable indexed draw batches grouped from a renderer's packed visibility frame on Trainium.

The simulator cases of tests/render/export/test_render_draw_batches.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.export.test_render_draw_batches'))
