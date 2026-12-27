"""sensor_mount_randomization on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``launch`` fixture runs with its ``level1`` branch, whose launches tests/support/chip_rerun.py sends
to the device.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.sensors.models.test_sensor_mount_randomization'))
