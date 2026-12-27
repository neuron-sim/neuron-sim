"""``cable_layered_spool`` on a NeuronCore: the simulator cases of tests/cable/supports/test_cable_layered_spool.py,
with every launch sent to the device by tests/support/chip_rerun.py."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.cable.supports.test_cable_layered_spool'))
