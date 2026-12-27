"""Batched blocker search and variable-width percentage-closer shadow filtering on Trainium.

The simulator cases of tests/render/lighting/test_soft_shadow.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.lighting.test_soft_shadow'))
