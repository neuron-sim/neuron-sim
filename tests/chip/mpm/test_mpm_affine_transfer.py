"""The simulator kernel cases of mpm_affine_transfer, launched on the NeuronCore.

Includes the subnormal cases of 2026-12-28 (``mpm_grid_update.static.held``): test_transfer case 'subnormal' (a node
of mass below 2**-131 kg).
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.core.test_mpm_affine_transfer'))
