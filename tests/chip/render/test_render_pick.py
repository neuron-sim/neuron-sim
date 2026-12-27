"""Nearest eligible instance, primitive and world position at queried pixels of layered camera images on Trainium.

The simulator cases of tests/render/core/test_render_pick.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.core.test_render_pick'))
