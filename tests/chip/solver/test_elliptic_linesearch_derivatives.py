"""elliptic_linesearch_derivatives on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.solver.newton.test_elliptic_linesearch_derivatives', exclude={
    'test_compile_and_capacity': 'compile and capacity checks; launches nothing',
}))
