"""Brown-Conrady sampling maps and ideal camera rays for batched camera views on Trainium.

The simulator cases of tests/render/core/test_render_lens_distortion.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.core.test_render_lens_distortion'))
