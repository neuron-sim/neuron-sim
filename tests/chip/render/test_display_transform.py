"""Runtime camera exposure, Reinhard mapping and sRGB image output on Trainium.

The simulator cases of tests/render/texture/test_display_transform.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.texture.test_display_transform'))
