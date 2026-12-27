"""implicit_pd_soft_limits on a NeuronCore: the simulator cases of tests/actuation/pd/test_implicit_pd_soft_limits.py with every kernel
launch on the chip, against the same reference and the same tolerances."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.actuation.pd.test_implicit_pd_soft_limits'))
