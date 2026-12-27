"""Specular environment lighting from a shared prefiltered cubemap on Trainium.

The simulator cases of tests/render/lighting/test_render_env_specular.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.lighting.test_render_env_specular'))
