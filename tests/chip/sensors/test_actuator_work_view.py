"""actuator_work_view on a NeuronCore: the simulator tests, each kernel launch on the device, and the query of a
simulator Sim (``sim.query("actuator_work_view", ...)``) with its launches there.

The simulator tests' ``execute`` fixture runs with its ``nki`` branch, whose launches tests/support/chip_rerun.py sends
to the device.
"""

import pytest

from tests.sensors.wiring import test_actuator_work_view as query
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.sensors.observation.test_actuator_work_view'))


def test_query_on_chip():
    """The simulator test of the query (one kernel build, no NumPy reference, every field within 16 float32 eps of
    1 + |value| of the reference on the same frame, two frames with the ledger carried) with every launch on the
    NeuronCore."""
    with launched() as block:
        query.test_actuator_work_view_query_on_simulator()
    assert block.launches >= 2, block.launches
