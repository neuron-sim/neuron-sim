"""group_observation_stats on a NeuronCore: the simulator cases, each kernel launch on the device."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.sensors.observation.test_group_observation_stats'))
