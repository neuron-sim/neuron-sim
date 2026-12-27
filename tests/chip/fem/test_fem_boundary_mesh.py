"""fem_boundary_mesh on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.fem.core.test_fem_boundary_mesh'))
