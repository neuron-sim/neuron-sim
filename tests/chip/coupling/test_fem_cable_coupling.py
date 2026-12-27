"""fem_cable_coupling on a NeuronCore: the simulator cases of test_fem_cable_coupling.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; the simulator
test counts ``nki.simulate`` calls, which on the chip are the launches that reached the device
(tests/support/chip_rerun.py).
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.coupling.deformable.test_fem_cable_coupling'))
