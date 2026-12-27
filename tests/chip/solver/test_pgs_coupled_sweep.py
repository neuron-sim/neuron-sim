"""pgs_coupled_sweep on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.solver.pgs.test_pgs_coupled_sweep', exclude={
    'test_kernel_invalid_schedule': 'build refuses the schedule before any launch',
}))
