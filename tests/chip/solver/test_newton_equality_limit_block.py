"""newton_equality_limit_block on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

LEVEL_2 = "level 2 compiles for trn2 and runs the compiler's simulation; level 1 is the launch, replayed on the chip"

globals().update(rerun('tests.solver.newton.test_newton_equality_limit_block', exclude={
    'test_caller_ownership': "emits into a caller's context; launches nothing",
    'test_shared_column[0.18-0.0-True-2]': LEVEL_2,
    'test_shared_column[0.18--400.0-False-2]': LEVEL_2,
    'test_shared_column[-0.101-0.0-True-2]': LEVEL_2,
    'test_row_masks[7-1-True-2]': LEVEL_2,
    'test_row_masks[129-2-False-2]': LEVEL_2,
}))
