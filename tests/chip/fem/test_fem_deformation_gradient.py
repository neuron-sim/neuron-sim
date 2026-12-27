"""fem_deformation_gradient on the NeuronCore: the simulator cases, bit for bit against the reference."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.fem.core.test_fem_deformation_gradient'))
