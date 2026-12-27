"""environment_clone on a NeuronCore: the simulator cases of tests/io/state/test_environment_clone.py with every kernel launch
on the chip, against the same reference and the same tolerances."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.io.state.test_environment_clone'))
