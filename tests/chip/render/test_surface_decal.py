"""Oriented box decals with layer-major receiver tiles and runtime atlas gathers on Trainium.

The simulator cases of tests/render/texture/test_surface_decal.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.texture.test_surface_decal'))
