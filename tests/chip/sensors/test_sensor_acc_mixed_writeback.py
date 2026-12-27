"""sensor_acc_mixed_writeback on a NeuronCore: the simulator cases, each kernel launch on the device."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.sensors.core.test_sensor_acc_mixed_writeback'))
