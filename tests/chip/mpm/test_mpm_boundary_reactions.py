"""The simulator kernel cases of mpm_boundary_reactions, launched on the NeuronCore.

Includes the subnormal cases of 2026-12-28 (``mpm_grid_update.static.held``): test_accounts cases 'subnormal' and
'subnormal_support' (a node support of 2**-138 kg).
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.domain.test_mpm_boundary_reactions'))
