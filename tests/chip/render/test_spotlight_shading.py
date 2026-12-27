"""Spotlight cone weights, percentage-closer shadows and linear direct lighting of surface points on Trainium.

The simulator cases of tests/render/lighting/test_spotlight_shading.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.lighting.test_spotlight_shading'))
