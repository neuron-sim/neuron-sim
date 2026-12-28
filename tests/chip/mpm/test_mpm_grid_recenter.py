"""The simulator kernel cases of mpm_grid_recenter, launched on the NeuronCore.

Includes the subnormal cases of 2026-12-28 (``mpm_grid_update.static.held``): test_recenter case 'subnormal' (a node
of subnormal mass).
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.domain.test_mpm_grid_recenter'))
