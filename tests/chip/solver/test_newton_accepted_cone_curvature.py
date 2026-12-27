"""newton_accepted_cone_curvature on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.solver.newton.test_newton_accepted_cone_curvature', exclude={
    'test_resident_ownership': "emits into a caller's context; launches nothing",
}))
