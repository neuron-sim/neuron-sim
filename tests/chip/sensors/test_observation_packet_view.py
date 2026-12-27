"""observation_packet_view on a NeuronCore: the simulator tests, each kernel launch on the device."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.sensors.observation.test_observation_packet_view'))
