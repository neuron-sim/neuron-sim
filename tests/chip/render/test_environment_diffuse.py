"""Project dynamic cubemaps onto nine real harmonics and recover diffuse light on Trainium.

The simulator cases of tests/render/lighting/test_environment_diffuse.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.lighting.test_environment_diffuse'))
