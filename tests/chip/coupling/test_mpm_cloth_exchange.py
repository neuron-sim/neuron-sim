"""mpm_cloth_exchange on a NeuronCore: the simulator cases of test_mpm_cloth_exchange.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_rerun.py for how the launches reach the device.

Known failure on trn2 (2026-12-27), so the operator stays 'simulator': in the second frame of the 129-environment
feedback case, grid_velocity of environment 8 at grid node 62 (grid mass 8.4e-6) is 1.22 times the 16-eps bound
(0.049104690 against 0.049102247); every other case and field passes. The grid mass and momentum are bit-identical
to the simulator's; the exchange divides the impulse by that small mass, which magnifies sub-ulp differences of
the chip's rsqrt (correctly rounded within 0.8 ulp, the simulator's within 1.04 ulp) and of the kernel's
reciprocal-and-multiply against the reference's division. The simulator passes the same case at 0.94 of the bound,
and with one Newton step on its reciprocal and rsqrt it also lands on 1.22. NKI has no float division that would
match the reference.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.coupling.deformable.test_mpm_cloth_exchange'))
