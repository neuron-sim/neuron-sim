"""group_observation_stats on a NeuronCore: the simulator cases, each kernel launch on the device."""

import pytest

from tests.sensors.wiring import test_group_observation_stats as query
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.sensors.observation.test_group_observation_stats'))


def test_query_on_chip():
    """The simulator test of the query (one kernel build, one launch per frame reducing over every environment, no
    NumPy reference, three frames with the statistics carried, within the kernel test's bounds of the reference)
    with every launch on the NeuronCore."""
    with launched() as block:
        query.test_group_observation_stats_query_on_simulator()
    assert block.launches >= 3, block.launches
