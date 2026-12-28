"""joint_load_envelope on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``execute`` fixture runs with its ``nki`` branch, whose launches tests/support/chip_rerun.py sends
to the device.
"""

import pytest

from tests.sensors.wiring import test_joint_load_envelope as query
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.sensors.observation.test_joint_load_envelope'))


def test_query_on_chip():
    """The simulator test of the query (one kernel build, no NumPy reference, three frames with the state carried, a
    reset and a NaN load, within the kernel test's bounds of the reference) with every launch on the NeuronCore."""
    with launched() as block:
        query.test_joint_load_envelope_query_on_simulator()
    assert block.launches >= 3, block.launches
