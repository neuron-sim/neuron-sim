"""sensor_clock_randomization on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``kernel`` fixture runs with its ``nki`` branch, whose launches tests/support/chip_rerun.py sends
to the device.
"""

import pytest

from tests.sensors.wiring import test_sensor_terms_device as terms
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.sensors.models.test_sensor_clock_randomization'))


def test_sensor_term_on_chip():
    """The simulator test of the in-step term ``Options(sensor_clock_randomization=...)`` (the kernel builds, no NumPy
    reference, the result of the term's reference path on the same inputs within the operator's kernel-test
    bound) with every launch on the NeuronCore."""
    with launched() as block:
        terms.test_sensor_term_runs_its_kernel_on_the_simulator('sensor_clock_randomization')
    assert block.launches >= 1, block.launches
