"""mpm_cloth_exchange on a NeuronCore: the simulator cases of test_mpm_cloth_exchange.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.

In the second frame of the 129-environment feedback case, grid_velocity of environment 8 at grid node 62 (grid
mass 8.4e-6) reads 0.049104690 on trn2, 1.22 times the 16-eps bound from the float32 reference (0.049102247). The
float64 reference there is 0.049105734: the chip is 0.5 bounds from it, the float32 reference 1.74. The exchange
divides an impulse by that small mass and subtracts it from a velocity of the same size, and the float32 reference
departs from the float64 one by up to 12.9 bounds at such nodes, so the simulator test measures each value from
the float64 reference with the float32 reference's own distance added to the bound (``_check``).
"""

import pytest

from tests.coupling.deformable import test_mpm_cloth_exchange as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

level = device_fixture(cases.level, cases, scope='module')
frames = device_fixture(cases.frames, cases, param=None, scope='module',
                        params=[(1, 'center'), (7, 'mixed'), (129, 'feedback'), (7, 'empty'), (7, 'rectangular')])

test_exchange_on_trainium = device_variant(cases.test_exchange, cases, launched_in_setup=True)
test_balance_and_independent_trajectory_on_trainium = device_variant(cases.test_balance_and_independent_trajectory,
                                                                     cases, launched_in_setup=True)
test_masks_and_no_response_on_trainium = device_variant(cases.test_masks_and_no_response, cases, launched_in_setup=True)
