"""Ranks missing texture pages by visible sample weight in one request queue per environment on Trainium.

The simulator cases of tests/render/texture/test_texture_page_requests.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.texture.test_texture_page_requests'))
