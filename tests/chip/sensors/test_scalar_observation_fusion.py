"""scalar_observation_fusion on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``launch`` fixture runs with its ``nki`` branch, whose launches tests/support/chip_rerun.py sends
to the device.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.sensors.models.test_scalar_observation_fusion'))
