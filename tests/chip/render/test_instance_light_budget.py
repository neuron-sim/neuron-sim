"""Budgeted direct light selection for world-space draw instances on Trainium.

The simulator cases of tests/render/lighting/test_instance_light_budget.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.lighting.test_instance_light_budget'))
