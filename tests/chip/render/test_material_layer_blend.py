"""Blend colour, roughness and tangent-space normals of material layers per pixel on Trainium.

The simulator cases of tests/render/core/test_material_layer_blend.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.core.test_material_layer_blend'))
