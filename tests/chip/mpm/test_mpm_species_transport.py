"""The simulator kernel cases of mpm_species_transport, launched on the NeuronCore.

Includes the subnormal cases of 2026-12-28 (``mpm_grid_update.static.held``): test_subnormal_node_mass and
test_subnormal_stock.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.domain.test_mpm_species_transport'))
