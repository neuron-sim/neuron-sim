"""observation_history on a NeuronCore: the simulator sequences, device state fed back across frames."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.sensors.observation.test_observation_history'))
