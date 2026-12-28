"""rk4_transient_contact_velocity on a NeuronCore: the simulator case of test_rk4_transient_contact_velocity.py
launched there.

Inputs, the MuJoCo C step it is checked against and the comparison (tolerances included) are those of the simulator
test; see tests/support/chip_rerun.py for how the launches reach the device.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.rigid.integrators.test_rk4_transient_contact_velocity'))
