"""mpm_cable_exchange on a NeuronCore: the simulator cases of test_mpm_cable_exchange.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_rerun.py for how the launches reach the device.

Includes the subnormal case of 2026-12-28 (``mpm_grid_update.static.held``): test_exchange and test_transfer case
'subnormal'.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.coupling.deformable.test_mpm_cable_exchange'))
