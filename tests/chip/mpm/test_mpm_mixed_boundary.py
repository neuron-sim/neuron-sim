"""The simulator kernel cases of mpm_mixed_boundary, launched on the NeuronCore.

The unit's ``seams`` case puts particles at rest on, one ulp beside and several periods out of every periodic face,
also with an origin where the origin plus a remainder just below the period rounds to the upper face, and its
``subnormal_seam`` case a subnormal displacement below a face at 0; the chip, the NKI simulator and the reference
wrap them bit for bit alike into [0, period).
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.domain.test_mpm_mixed_boundary'))
