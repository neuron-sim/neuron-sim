"""view_force_budget on a NeuronCore: the simulator cases, each launch on the device, against the reference."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.sensors.observation.test_view_force_budget'))
