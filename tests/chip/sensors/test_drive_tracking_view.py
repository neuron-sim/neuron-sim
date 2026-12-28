"""drive_tracking_view on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``execute`` fixture runs with its ``nki`` branch, whose launches tests/support/chip_rerun.py sends
to the device.
"""

import pytest

from tests.sensors.wiring import test_drive_tracking_view as query
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.sensors.observation.test_drive_tracking_view'))


def test_query_on_chip():
    """The simulator test of the query (kernel builds, no NumPy reference, three frames with the state carried and a
    pending command, the numeric state within 16 float32 eps of 1 + |value| of the reference) with every launch on
    the NeuronCore."""
    with launched() as block:
        query.test_drive_tracking_view_query_on_simulator()
    assert block.launches >= 3, block.launches
