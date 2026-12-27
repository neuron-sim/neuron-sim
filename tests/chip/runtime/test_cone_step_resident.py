"""cone_step_resident on a NeuronCore: the simulator cases of tests/runtime/fused/test_cone_step_resident.py with every kernel launch
on the chip, against the same reference and the same tolerances."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.runtime.fused.test_cone_step_resident'))
