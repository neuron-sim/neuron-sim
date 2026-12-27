"""frictionless_row_position on a NeuronCore: the simulator cases of tests/constraint/contact_rows/test_frictionless_row_position.py with every kernel launch
on the chip, against the same reference and the same tolerances."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.constraint.contact_rows.test_frictionless_row_position'))
