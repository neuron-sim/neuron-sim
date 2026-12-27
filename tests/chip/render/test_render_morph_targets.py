"""Sparse bind-space morph target blending with normalized normals and local bounds on Trainium.

The simulator cases of tests/render/export/test_render_morph_targets.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.export.test_render_morph_targets'))
