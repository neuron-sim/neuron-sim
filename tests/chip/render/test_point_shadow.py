"""Point-light cube depth lookup and seamless four-tap shadow comparison on Trainium.

The simulator cases of tests/render/lighting/test_point_shadow.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.lighting.test_point_shadow'))
