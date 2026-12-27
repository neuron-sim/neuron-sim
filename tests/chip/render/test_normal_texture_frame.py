"""Runtime-bound tangent frames and tangent-space normal mapping on trn2 on Trainium.

The simulator cases of tests/render/texture/test_normal_texture_frame.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.texture.test_normal_texture_frame'))
