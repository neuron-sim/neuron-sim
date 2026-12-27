"""linesearch_resident on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.solver.linesearch.test_linesearch_resident', exclude={
    'test_nested_plan': 'builds the nested resident plan only; launches nothing',
}))
