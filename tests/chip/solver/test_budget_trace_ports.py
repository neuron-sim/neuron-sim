"""budget_trace_ports on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.solver.linesearch.test_budget_trace_ports', exclude={
    'test_invalid_mapping_rejected': 'the mapping is refused before any launch',
}))
