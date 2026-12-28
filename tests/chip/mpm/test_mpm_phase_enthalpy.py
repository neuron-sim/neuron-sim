"""The simulator kernel cases of mpm_phase_enthalpy, launched on the NeuronCore.

test_subnormal_node_capacity included: a capacity at or below the smallest normal float32 is empty
(mpm_grid_update.static.held); test_subnormal_particle_capacity: a particle heat capacity there has no reciprocal.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.thermal.test_mpm_phase_enthalpy'))
