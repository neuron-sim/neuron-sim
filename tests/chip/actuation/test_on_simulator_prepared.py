"""actuator_second_order, drive_electrothermal, drive_fractional_delay, drive_inverse_map, drive_joint_limits,
drive_overload_budget, drive_power_efficiency, drive_power_priority, drive_thermal, dual_encoder_elastic,
overrunning_drive and regen_diversion wiring on a NeuronCore: the simulator cases of
tests/actuation/wiring/test_on_simulator_prepared.py with every kernel launch on the chip."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip
globals().update(rerun('tests.actuation.wiring.test_on_simulator_prepared'))
