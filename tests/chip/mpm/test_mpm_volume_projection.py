"""The simulator kernel cases of mpm_volume_projection, launched on the NeuronCore."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.material.test_mpm_volume_projection'))
