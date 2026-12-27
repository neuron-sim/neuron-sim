"""newton_resident_plan on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.solver.newton.test_newton_resident_plan', exclude={
    'test_stale_backedge': 'plan validation of a miswired program only; launches nothing',
    'test_invalid_configuration': 'the configuration is refused before any launch',
    'test_cone_ports_and_workspace': "checks the plan's ports and workspace; launches nothing",
}))
