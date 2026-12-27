"""Per-view survival counts, trimmed log metering and temporal exposure adaptation on Trainium.

The simulator cases of tests/render/texture/test_auto_exposure.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.texture.test_auto_exposure'))
