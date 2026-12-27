"""``cable_dissipation_heat`` on a NeuronCore: the simulator cases of
tests/cable/thermal/test_cable_dissipation_heat.py, with every launch sent to the device by
tests/support/chip_rerun.py."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.cable.thermal.test_cable_dissipation_heat'))
