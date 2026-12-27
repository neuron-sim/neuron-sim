"""The simulator kernel cases of mpm_source_boundary_path, launched on the NeuronCore."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.core.test_mpm_source_boundary_path'))
