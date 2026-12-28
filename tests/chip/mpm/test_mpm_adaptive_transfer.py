"""The simulator kernel cases of mpm_adaptive_transfer, launched on the NeuronCore.

Includes test_transfer mode 'subnormal' (2026-12-28, ``mpm_grid_update.static.held``): a particle whose weight total
is at or below the smallest normal float32 has no support.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.core.test_mpm_adaptive_transfer'))
