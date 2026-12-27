"""payload_randomization on a NeuronCore: the simulator cases of tests/io/randomization/test_payload_randomization.py with every kernel launch
on the chip, against the same reference and the same tolerances."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.io.randomization.test_payload_randomization'))
