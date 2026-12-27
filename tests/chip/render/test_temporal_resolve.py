"""Reprojects previous camera frames and blends accepted history into linear RGB on Trainium.

The simulator cases of tests/render/texture/test_temporal_resolve.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.texture.test_temporal_resolve'))
