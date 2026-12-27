"""The simulator kernel cases of mpm_velocity_constraints, launched on the NeuronCore."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.domain.test_mpm_velocity_constraints'))
