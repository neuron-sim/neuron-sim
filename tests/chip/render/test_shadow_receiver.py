"""Receiver-plane depth bias and bilinear four-tap percentage-closer shadow comparison on Trainium.

The simulator cases of tests/render/lighting/test_shadow_receiver.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.lighting.test_shadow_receiver'))
