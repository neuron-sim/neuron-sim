"""body_mass_redistribution on a NeuronCore: the simulator cases of tests/io/randomization/test_body_mass_redistribution.py with every kernel launch
on the chip, against the same reference and the same tolerances."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.io.randomization.test_body_mass_redistribution'))
