"""Thin-surface shading with independent front and back materials and opposite-side transmission on Trainium.

The simulator cases of tests/render/core/test_two_sided_material.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.core.test_two_sided_material'))
