"""newton_accepted_limit on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.solver.newton.test_newton_accepted_limit_cases', exclude={
    'test_resident_ownership': "emits into a caller's context; launches nothing",
    'test_capacity': 'capacity check of the built kernel; launches nothing',
}))
