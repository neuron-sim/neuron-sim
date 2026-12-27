"""Box-projected local reflections from shared RGB cubemaps on Trainium.

The simulator cases of tests/render/lighting/test_reflection_probe.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.lighting.test_reflection_probe'))
