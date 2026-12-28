"""fem_cloth_advance on a NeuronCore: the simulator cases of test_fem_cloth_advance.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_rerun.py for how the launches reach the device. The operator is status "simulator": the
fem-cloth link refuses device "trainium" at attach, so its only public reach runs on cpu and the simulator.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.coupling.deformable.test_fem_cloth_advance'))
