"""The simulator kernel cases of mpm_heat_capacity_curve, launched on the NeuronCore."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.thermal.test_mpm_heat_capacity_curve'))
