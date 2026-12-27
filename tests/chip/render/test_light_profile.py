"""Point-light irradiance from tabulated angular intensity profiles on Trainium.

The simulator cases of tests/render/lighting/test_light_profile.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.lighting.test_light_profile'))
