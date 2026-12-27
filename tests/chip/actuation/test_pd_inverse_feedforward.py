"""pd_inverse_feedforward on a NeuronCore: the simulator cases of tests/actuation/pd/test_pd_inverse_feedforward.py with every kernel
launch on the chip, against the same reference and the same tolerances."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.actuation.pd.test_pd_inverse_feedforward'))
