"""actuation's transmit on a NeuronCore: the simulator cases of tests/actuation/core/test_actuation_transmit.py with
every kernel launch on the chip, against the same reference and the same tolerances.

Written before a chip run: none of these cases has run on a NeuronCore yet."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.actuation.core.test_actuation_transmit'))
