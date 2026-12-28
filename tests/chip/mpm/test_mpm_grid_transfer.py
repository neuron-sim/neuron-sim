"""The simulator kernel cases of mpm_grid_transfer, launched on the NeuronCore.

Includes the subnormal cases of 2026-12-28 (``mpm_grid_update.static.held``): test_transfer case 'subnormal' (a
target node of mass 2**-135 kg).
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.core.test_mpm_grid_transfer'))
