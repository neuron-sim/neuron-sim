"""Anisotropic midpoint filtering of runtime RGB atlas rectangles on trn2 on Trainium.

The simulator cases of tests/render/texture/test_texture_anisotropic.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.texture.test_texture_anisotropic'))
