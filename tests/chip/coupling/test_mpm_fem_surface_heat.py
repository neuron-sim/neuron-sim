"""mpm_fem_surface_heat on a NeuronCore: the simulator cases of test_mpm_fem_surface_heat.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_rerun.py for how the launches reach the device.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.coupling.deformable.test_mpm_fem_surface_heat'))
