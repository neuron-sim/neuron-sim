"""cable_rigid_slider on a NeuronCore: the simulator cases of test_cable_rigid_slider.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_rerun.py for how the launches reach the device.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.coupling.cable_rigid.test_cable_rigid_slider'))
