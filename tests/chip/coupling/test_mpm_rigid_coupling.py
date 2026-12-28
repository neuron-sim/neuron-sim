"""mpm_rigid_coupling on a NeuronCore: the simulator cases of test_mpm_rigid_coupling.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_rerun.py for how the launches reach the device.

Includes the subnormal case of 2026-12-28 (``mpm_grid_update.static.held``): test_simulated case 'subnormal'.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.coupling.mpm_rigid.test_mpm_rigid_coupling'))
