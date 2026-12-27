"""Two-frame screen-space motion of packed renderer instances matched by identity, on Trainium.

The simulator cases of tests/render/export/test_render_motion.py, launched on a NeuronCore. ``test_motion`` counts
simulator calls there; here it counts the launches on the chip.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.export.test_render_motion'))
