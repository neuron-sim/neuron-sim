"""Two-frame rigid pose sampling over per-camera shutter intervals for an external renderer on Trainium.

The simulator cases of tests/render/export/test_render_shutter_samples.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.export.test_render_shutter_samples'))
