"""sph_fem_heat_exchange on a NeuronCore: the simulator cases of test_sph_fem_heat_exchange.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_rerun.py for how the launches reach the device. The operator stays status "reference": its
kernel has no device entry, so the coupling topic refuses the term on the simulator and runs it on cpu only.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.coupling.deformable.test_sph_fem_heat_exchange'))
