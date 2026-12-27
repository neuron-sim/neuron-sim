"""newton_eq_cone_block on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.solver.newton.test_newton_eq_cone_block', exclude={
    'test_caller_owns_block': "emits into a caller's context; launches nothing",
}))
