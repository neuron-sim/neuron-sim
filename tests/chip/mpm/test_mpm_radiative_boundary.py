"""The simulator kernel cases of mpm_radiative_boundary, launched on the NeuronCore.

test_boundary's 'subnormal' and 'subnormal_particle' cases included: a capacity at or below the smallest normal float32
is empty (mpm_grid_update.static.held).
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.thermal.test_mpm_radiative_boundary'))
