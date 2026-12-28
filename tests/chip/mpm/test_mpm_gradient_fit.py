"""The simulator kernel cases of mpm_gradient_fit, launched on the NeuronCore.

Includes the subnormal cases of 2026-12-28 (``mpm_grid_update.static.held``): test_nki cases 'subnormal' and
'underflow' (slot weights and squared singular values below 2**-126), and 'cell' (a rank cutoff squared below
2**-126 in units of the stencil's reach: no gradient support).
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.core.test_mpm_gradient_fit'))
