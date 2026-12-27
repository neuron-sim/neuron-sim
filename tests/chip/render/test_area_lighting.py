"""Direct lighting of surface points from one-sided rectangular emitters by fixed sample patterns on Trainium.

The simulator cases of tests/render/lighting/test_area_lighting.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.lighting.test_area_lighting'))
