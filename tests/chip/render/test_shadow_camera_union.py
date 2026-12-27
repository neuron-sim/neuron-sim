"""Shared directional shadow projections fitted to the union of batched camera frusta on Trainium.

The simulator cases of tests/render/lighting/test_shadow_camera_union.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.lighting.test_shadow_camera_union'))
