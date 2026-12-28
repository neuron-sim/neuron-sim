"""The simulator kernel cases of mpm_phase_stress, launched on the NeuronCore.

Includes test_subnormal_capacity_and_span (2026-12-28, ``mpm_grid_update.static.held``): a heat capacity or melting
span at or below the smallest normal float32.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.material.test_mpm_phase_stress'))
