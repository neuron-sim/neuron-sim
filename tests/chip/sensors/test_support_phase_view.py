"""support_phase_view on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``backend`` fixture runs with its ``nki`` branch, whose launches tests/support/chip_rerun.py sends
to the device.
"""

import pytest

from tests.sensors.wiring import test_support_phase_view as query
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.sensors.observation.test_support_phase_view'))


def test_query_on_chip():
    """The simulator test of the query (one kernel build, no NumPy reference, ten frames with the state carried, a
    complete gait cycle, an unsampled end and a reset, every field within 16 float32 eps of 1 + |value| of the
    reference) with every launch on the NeuronCore."""
    with launched() as block:
        query.test_support_phase_view_query_on_simulator()
    assert block.launches >= 10, block.launches
