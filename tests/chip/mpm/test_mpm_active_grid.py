"""The simulator kernel cases of mpm_active_grid, launched on the NeuronCore.

Includes the subnormal cases of 2026-12-28 (``mpm_grid_update.static.held``): test_subnormal_node_mass (a node of 3
* 2**-130 kg).
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.core.test_mpm_active_grid'))
