"""loop_sleep_transition on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.solver.sleep.test_loop_sleep_transition', exclude={
    'test_invalid_input': 'the inputs are refused before any launch',
}))
