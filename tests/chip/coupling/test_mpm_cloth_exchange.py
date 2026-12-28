"""mpm_cloth_exchange on a NeuronCore: the simulator cases of test_mpm_cloth_exchange.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_rerun.py for how the launches reach the device.

In the second frame of the 129-environment feedback case, grid_velocity of environment 8 at grid node 62 (grid
mass 8.4e-6) reads 0.049104690 on trn2, 1.22 times the 16-eps bound from the float32 reference (0.049102247). The
float64 reference there is 0.049105734: the chip is 0.5 bounds from it, the float32 reference 1.74. The exchange
divides an impulse by that small mass and subtracts it from a velocity of the same size, and the float32 reference
departs from the float64 one by up to 12.9 bounds at such nodes, so the simulator test measures each value from
the float64 reference with the float32 reference's own distance added to the bound (``_check``).

Includes the subnormal case of 2026-12-28 (``mpm_grid_update.static.held``): test_subnormal_node_mass.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.coupling.deformable.test_mpm_cloth_exchange'))
