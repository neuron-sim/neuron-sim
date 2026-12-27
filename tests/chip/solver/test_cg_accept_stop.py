"""cg_accept_stop on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.solver.cg.test_cg_accept_stop', exclude={
    'test_capacity_and_compilation': 'compile and capacity checks; launches nothing',
}))
