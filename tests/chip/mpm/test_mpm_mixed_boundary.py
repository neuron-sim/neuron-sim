"""The simulator kernel cases of mpm_mixed_boundary, launched on the NeuronCore.

The unit's ``seams`` case puts particles at rest on, one ulp beside and several periods out of every periodic face,
also with an origin where the origin plus a remainder just below the period rounds to the upper face, and its
``subnormal_seam`` case a subnormal displacement below a face at 0; the chip, the NKI simulator and the reference
wrap them bit for bit alike into [0, period), also with spacings that are not float32 numbers (0.1, 0.3, 0.7 and
0.2, 0.6, 1.3, the ``tenths`` and ``odd`` cases), where the reference computes the kernel's float32 remainder.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.domain.test_mpm_mixed_boundary'))
