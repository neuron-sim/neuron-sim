"""sensor_availability on a NeuronCore: the simulator frames, each launch on the device, bit for bit."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.sensors.models.test_sensor_availability'))
