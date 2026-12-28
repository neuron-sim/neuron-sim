"""The simulator kernel cases of mpm_combined_heat_boundary, launched on the NeuronCore.

Includes the subnormal cases of 2026-12-28 (``mpm_grid_update.static.held``): test_subnormal_node_mass (a node of
2**-130 kg) and test_subnormal_capacity (a particle heat capacity of 2**-120 J/(kg K) has no reciprocal).
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.thermal.test_mpm_combined_heat_boundary'))
