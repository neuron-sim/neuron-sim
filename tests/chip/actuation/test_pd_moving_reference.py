"""pd_moving_reference on a NeuronCore: the simulator cases of tests/actuation/pd/test_pd_moving_reference.py with every kernel
launch on the chip, against the same reference and the same tolerances."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.actuation.pd.test_pd_moving_reference'))
