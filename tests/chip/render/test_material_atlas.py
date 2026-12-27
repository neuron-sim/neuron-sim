"""Runtime material and mip rectangle lookup for packed RGB atlases on Trainium.

The simulator cases of tests/render/texture/test_material_atlas.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.texture.test_material_atlas'))
