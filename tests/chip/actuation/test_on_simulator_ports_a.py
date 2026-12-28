"""Port-only drive-chain inserts (actuator_bus_network, drive_current_slew, drive_loss_dispatch, drive_notch_response,
drive_path_timing, drive_reversal, drive_smooth_allocation, drive_speed_loop, friction_brake_drive, motor_power_off,
shared_current_limit) wiring on a NeuronCore: the simulator cases of
tests/actuation/wiring/test_on_simulator_ports_a.py with every kernel launch on the chip."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip
globals().update(rerun('tests.actuation.wiring.test_on_simulator_ports_a'))
