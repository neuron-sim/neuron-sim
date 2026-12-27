"""The simulator kernel cases of mpm_thermal_subcycle, launched on the NeuronCore."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.thermal.test_mpm_thermal_subcycle'))
