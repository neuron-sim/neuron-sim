"""The simulator kernel cases of mpm_thermal_subcycle, launched on the NeuronCore.

Includes test_frame case 'subnormal' (2026-12-28, ``mpm_grid_update.static.held``): particle and node heat
capacities at or below the smallest normal float32.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.thermal.test_mpm_thermal_subcycle'))
