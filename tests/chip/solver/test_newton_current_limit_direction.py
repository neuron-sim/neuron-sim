"""newton_current_limit_direction on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.solver.newton_directions.test_newton_current_limit_direction', exclude={
    'test_capacity': 'capacity check of the built kernel; launches nothing',
}))
