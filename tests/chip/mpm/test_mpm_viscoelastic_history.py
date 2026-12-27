"""The simulator kernel cases of mpm_viscoelastic_history, launched on the NeuronCore."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.material.test_mpm_viscoelastic_history'))
