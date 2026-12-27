"""Selects animation frames at runtime and filters seven texture channels jointly on Trainium.

The simulator cases of tests/render/texture/test_texture_sequence.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.texture.test_texture_sequence'))
