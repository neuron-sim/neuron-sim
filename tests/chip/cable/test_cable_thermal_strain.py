"""``cable_thermal_strain`` on a NeuronCore: the simulator cases of tests/cable/thermal/test_cable_thermal_strain.py,
with every launch sent to the device by tests/support/chip_rerun.py."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.cable.thermal.test_cable_thermal_strain'))
