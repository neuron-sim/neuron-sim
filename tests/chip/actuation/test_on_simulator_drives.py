"""Drive-chain operators (inserts and drive laws, action_delay_batch to winding_implicit_thermal) wiring on a
NeuronCore: the simulator cases of tests/actuation/wiring/test_on_simulator_drives.py with every kernel launch on
the chip."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.actuation.wiring.test_on_simulator_drives'))
