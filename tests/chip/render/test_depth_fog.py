"""Perspective depth fog on resident pixel tiles, with runtime camera ports on Trainium.

The simulator cases of tests/render/texture/test_depth_fog.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.texture.test_depth_fog'))
