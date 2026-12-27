"""``cable_distributed_mass`` on a NeuronCore: the simulator cases of
tests/cable/core/test_cable_distributed_mass.py, with every launch sent to the device by
tests/support/chip_rerun.py."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.cable.core.test_cable_distributed_mass'))
