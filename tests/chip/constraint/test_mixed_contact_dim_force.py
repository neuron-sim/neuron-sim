"""mixed_contact_dim_force on a NeuronCore: the simulator cases of tests/constraint/forces/test_mixed_contact_dim_force.py with every kernel launch
on the chip, against the same reference and the same tolerances."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.constraint.forces.test_mixed_contact_dim_force'))
