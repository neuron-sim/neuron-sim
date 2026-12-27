"""Direct spotlight shading modulated by a bilinear projector pattern with percentage-closer shadows on Trainium.

The simulator cases of tests/render/lighting/test_projector_light.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.lighting.test_projector_light'))
