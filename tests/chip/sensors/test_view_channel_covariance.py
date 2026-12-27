"""view_channel_covariance on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``backend`` fixture runs with its ``nki`` branch, whose launches tests/support/chip_rerun.py sends
to the device.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.sensors.observation.test_view_channel_covariance'))
