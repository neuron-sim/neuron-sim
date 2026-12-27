"""Runtime latitude-longitude environment lighting for float32 pixel batches on Trainium.

The simulator cases of tests/render/lighting/test_environment_lighting.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.lighting.test_environment_lighting'))
