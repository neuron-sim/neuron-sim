"""constraint_equality_tendon on a NeuronCore: the simulator cases of tests/constraint/core/test_constraint_equality_tendon.py with every kernel launch
on the chip, against the same reference and the same tolerances."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.constraint.core.test_constraint_equality_tendon'))
