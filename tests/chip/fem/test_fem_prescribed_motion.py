"""fem_prescribed_motion on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.fem.loads.test_fem_prescribed_motion'))
