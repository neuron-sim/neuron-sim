"""The simulator kernel cases of mpm_convective_heat, launched on the NeuronCore.

Includes test_subnormal_capacity (2026-12-28, ``mpm_grid_update.static.held``): a particle or node heat capacity at
or below the smallest normal float32 has no reciprocal.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.thermal.test_mpm_convective_heat'))
