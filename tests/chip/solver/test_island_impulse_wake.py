"""island_impulse_wake on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.solver.sleep.test_island_impulse_wake', exclude={
    'test_nki_bad_endpoint': 'the endpoint is refused before any launch',
}))
