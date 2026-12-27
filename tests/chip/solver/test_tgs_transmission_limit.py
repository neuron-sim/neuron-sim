"""tgs_transmission_limit on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.solver.tgs.test_tgs_transmission_limit', exclude={
    'test_empty_axes[0-2-1]': 'no environments: nothing is launched, in the simulator either',
}))
